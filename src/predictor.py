"""
predictor.py — Full prediction pipeline orchestrator.

Responsibilities:
  - Load a village, compute a global shift from example truths (when available),
    then iterate over every plot to produce an AlignmentResult + ConfidenceResult.
  - Decide per-plot: "corrected" (confidence ≥ threshold) or "flagged".
  - Collect results into a GeoDataFrame ready for output.py.

This module owns the main loop and stitches together loader, vision,
alignment, and confidence.  It should be easy to read top-to-bottom as a
description of the end-to-end method.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import geopandas as gpd
import numpy as np
import rasterio
from tqdm import tqdm

from src.alignment import (
    AlignmentResult,
    apply_shift_to_geom,
    estimate_global_shift,
    estimate_plot_shift_from_imagery,
    NCCTemplateStrategy,
    DistanceTransformStrategy,
)
from src.confidence import (
    ConfidenceResult,
    EdgeEvidence,
    compute_edge_evidence,
    estimate_confidence,
    original_vs_candidate_scores,
)
from src.config import Config
from src.loader import VillageData, load_village
from src.vision import extract_boundary_patch, extract_patch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-plot result container
# ---------------------------------------------------------------------------

@dataclass
class PlotPrediction:
    """
    Prediction for one plot.

    Attributes
    ----------
    plot_number:
        Echoes the input plot identifier.
    status:
        ``"corrected"`` or ``"flagged"``.
    confidence:
        Confidence in [0, 1] (only meaningful for ``"corrected"`` plots).
    method_note:
        Short description of how the prediction was made.
    geometry:
        Predicted geometry (corrected) or original geometry (flagged),
        in EPSG:4326.
    alignment:
        The AlignmentResult for this plot (useful for debugging).
    confidence_result:
        The full ConfidenceResult breakdown (useful for debugging).
    """

    plot_number: str
    status: str
    confidence: float
    method_note: str
    geometry: object  # Shapely geometry
    alignment: Optional[AlignmentResult] = None
    confidence_result: Optional[ConfidenceResult] = None
    original_alignment_score: float = 0.0
    candidate_alignment_score: float = 0.0
    alignment_improvement: float = 0.0


@dataclass
class PlotEvidence:
    """Intermediate per-plot evidence collected before village-level calibration."""

    plot_number: str
    geometry: object
    props: dict
    alignment: AlignmentResult
    edge_evidence: EdgeEvidence
    original_alignment_score: float
    candidate_alignment_score: float
    alignment_improvement: float


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class Predictor:
    """
    Orchestrates the full village-level prediction pipeline.

    Usage
    -----
    ::

        predictor = Predictor(cfg=Config())
        predictions = predictor.run(village_dir="d:/Bhume/Malatavadi")

    Parameters
    ----------
    cfg:
        A Config instance.  Defaults are reasonable for most villages.
    """

    def __init__(self, cfg: Optional[Config] = None) -> None:
        self.cfg = cfg or Config()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, village_dir: str | Path) -> gpd.GeoDataFrame:
        """
        Run the full prediction pipeline for one village.

        Parameters
        ----------
        village_dir:
            Path to a village bundle directory containing ``input.geojson``
            and ``imagery.tif``.

        Returns
        -------
        gpd.GeoDataFrame
            Contract-shaped predictions with columns:
            ``plot_number``, ``status``, ``confidence``, ``method_note``,
            ``geometry``.  CRS is EPSG:4326.
        """
        village = load_village(
            village_dir,
            starter_kit_root=self.cfg.starter_kit_root,
            print_report=True,
        )
        logger.info("Starting prediction run for village: %s", village.slug)

        # --- Step 1: Estimate village-wide global shift --------------------
        global_shift = self._compute_global_shift(village)

        # --- Step 2: Collect plot-level alignment/evidence -----------------
        evidences: list[PlotEvidence] = []
        
        start_time = time.time()

        with rasterio.open(village.imagery_path) as img_src:
            for plot_number in tqdm(
                village.plots.index,
                desc=f"Processing {village.slug}",
                unit="plot",
            ):
                pred = self._predict_one_plot(
                    plot_number=plot_number,
                    village=village,
                    img_src=img_src,
                    global_shift=global_shift,
                )
                evidences.append(
                    PlotEvidence(
                        plot_number=pred.plot_number,
                        geometry=village.get_plot_geom(plot_number),
                        props=village.get_plot_props(plot_number),
                        alignment=pred.alignment or AlignmentResult(0.0, 0.0, "no_shift", 0.0),
                        edge_evidence=(
                            pred.confidence_result.edge_evidence
                            if pred.confidence_result is not None
                            else EdgeEvidence(0.0, 0.0, 0.0, 0.0, float("inf"))
                        ),
                        original_alignment_score=pred.original_alignment_score,
                        candidate_alignment_score=pred.candidate_alignment_score,
                        alignment_improvement=pred.alignment_improvement,
                    )
                )

        neighbor_shifts = self._compute_local_neighbor_shifts(village, evidences)
        predictions = [
            self._finalize_prediction(
                evidence=evidence,
                global_shift=global_shift,
                neighbor_shifts=neighbor_shifts.get(evidence.plot_number, []),
            )
            for evidence in evidences
        ]

        elapsed = time.time() - start_time
        
        # --- Step 3: Structured Logging Summary ----------------------------
        self._log_calibration_summary(village.slug, predictions, elapsed)

        return self._to_geodataframe(predictions)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_global_shift(
        self, village: VillageData
    ) -> Optional[AlignmentResult]:
        """
        Compute a village-wide global shift from example truths, if available.
        Returns None when no truths are present.
        """
        if village.example_truths is None or len(village.example_truths) == 0:
            logger.warning(
                "No example_truths for %s — global shift unavailable. "
                "All plots without imagery evidence will be flagged.",
                village.slug,
            )
            return None

        try:
            shift = estimate_global_shift(
                plots_4326=village.plots,
                example_truths_4326=village.example_truths,
            )
            return shift
        except ValueError as exc:
            logger.warning("Could not compute global shift: %s", exc)
            return None

    def _compute_local_neighbor_shifts(
        self,
        village: VillageData,
        evidences: list[PlotEvidence],
    ) -> dict[str, list[tuple[float, float]]]:
        """
        Find nearby plots and return their proposed shifts for local consistency.

        Agreement with neighbors is only a confidence feature; it never changes
        the chosen shift.  Distances are measured in a local projected CRS.
        """
        if not evidences:
            return {}

        lon = float(village.plots.geometry.iloc[0].centroid.x)
        epsg = f"EPSG:{32600 + int((lon + 180) // 6) + 1}"
        plots_u = village.plots.to_crs(epsg)
        centroids = {
            str(pn): geom.centroid
            for pn, geom in plots_u.geometry.items()
        }
        by_plot = {e.plot_number: e for e in evidences}
        result: dict[str, list[tuple[float, float]]] = {}

        for evidence in evidences:
            centroid = centroids.get(evidence.plot_number)
            if centroid is None:
                result[evidence.plot_number] = []
                continue

            nearby: list[tuple[float, tuple[float, float]]] = []
            for other_pn, other in by_plot.items():
                if other_pn == evidence.plot_number:
                    continue
                other_centroid = centroids.get(other_pn)
                if other_centroid is None:
                    continue
                dist = centroid.distance(other_centroid)
                if dist <= self.cfg.neighbor_radius_m and other.alignment.method != "no_shift":
                    nearby.append((dist, (other.alignment.dx_m, other.alignment.dy_m)))

            nearby.sort(key=lambda item: item[0])
            result[evidence.plot_number] = [
                shift for _, shift in nearby[: self.cfg.neighbor_max_count]
            ]

        return result

    def _parcel_area_sqm(self, props: dict) -> Optional[float]:
        """Best available observable parcel area for conservative gates."""
        recorded = props.get("recorded_area_sqm")
        pot = props.get("pot_kharaba_ha") or 0.0
        if recorded is not None and float(recorded) > 0:
            return float(recorded) + float(pot) * 10_000
        mapped = props.get("map_area_sqm")
        if mapped is not None and float(mapped) > 0:
            return float(mapped)
        return None

    def _dynamic_shift_limit(self, props: dict) -> float:
        """Scale maximum allowed translation by equivalent parcel radius."""
        area = self._parcel_area_sqm(props)
        if area is None:
            return self.cfg.max_shift_m
        radius = math.sqrt(area / math.pi)
        return min(self.cfg.max_shift_m, self.cfg.shift_radius_fraction * radius)

    def _small_parcel_factor(self, props: dict) -> float:
        """
        Return 1 for very small parcels and 0 for parcels above the configured
        reference area, with smooth interpolation between.
        """
        area = self._parcel_area_sqm(props)
        if area is None or self.cfg.small_parcel_area_sqm <= 0:
            return 0.0
        return max(0.0, min(1.0, 1.0 - area / self.cfg.small_parcel_area_sqm))

    def _finalize_prediction(
        self,
        evidence: PlotEvidence,
        global_shift: Optional[AlignmentResult],
        neighbor_shifts: list[tuple[float, float]],
    ) -> PlotPrediction:
        """Estimate calibrated confidence and emit corrected/flagged geometry."""
        cfg = self.cfg
        props = evidence.props
        alignment = evidence.alignment

        conf_result = estimate_confidence(
            alignment=alignment,
            patch=None,
            map_area_sqm=props.get("map_area_sqm"),
            recorded_area_sqm=props.get("recorded_area_sqm"),
            pot_kharaba_ha=props.get("pot_kharaba_ha"),
            global_shift=global_shift,
            min_confidence=cfg.min_confidence_to_correct,
            area_ratio_low=cfg.area_ratio_low,
            area_ratio_high=cfg.area_ratio_high,
            neighbor_sigma_m=cfg.neighbor_sigma_m,
            confidence_weights=cfg.confidence_weights,
            neighbor_shifts=neighbor_shifts,
            edge_evidence=evidence.edge_evidence,
            max_shift_m=cfg.max_shift_m,
            min_boundary_support=cfg.min_boundary_support,
            ambiguity_min_score_gap=cfg.ambiguity_min_score_gap,
        )

        dynamic_shift_limit = self._dynamic_shift_limit(evidence.props)
        small_factor = self._small_parcel_factor(evidence.props)
        required_improvement = (
            cfg.min_alignment_improvement
            + small_factor * cfg.small_parcel_improvement_bonus
        )
        if evidence.original_alignment_score >= cfg.official_good_enough_score:
            required_improvement += cfg.official_good_enough_margin

        required_ambiguity = (
            cfg.min_ambiguity_score_to_correct
            + small_factor * cfg.small_parcel_ambiguity_bonus
        )
        required_edge_support = (
            cfg.min_boundary_support
            + small_factor * cfg.small_parcel_edge_support_bonus
        )

        decision_flags = []
        if evidence.alignment_improvement < required_improvement:
            decision_flags.append("insufficient_improvement")
        if alignment.shift_magnitude_m > dynamic_shift_limit:
            decision_flags.append("shift_exceeds_dynamic_limit")
        if conf_result.ambiguity_factor < required_ambiguity:
            decision_flags.append("ambiguous_candidates")
        if conf_result.edge_evidence.supported_fraction < required_edge_support:
            decision_flags.append("weak_edge_support")
        if not conf_result.should_correct:
            decision_flags.append("confidence_below_threshold")
        if alignment.dx_m == 0 and alignment.dy_m == 0:
            decision_flags.append("zero_shift")

        should_accept = not decision_flags

        if should_accept:
            corrected_geom = apply_shift_to_geom(evidence.geometry, alignment.dx_m, alignment.dy_m)
            if corrected_geom.is_empty or not corrected_geom.is_valid:
                decision_flags.append("invalid_corrected_geometry")
                return PlotPrediction(
                    plot_number=evidence.plot_number,
                    status="flagged",
                    confidence=round(conf_result.score * 0.5, 4),
                    method_note=f"Flagged: invalid corrected geometry. {conf_result.notes}",
                    geometry=evidence.geometry,
                    alignment=alignment,
                    confidence_result=conf_result,
                )

            logger.info(
                "corrected plot=%s conf=%.3f align=%.2f ambiguity=%.2f "
                "stability=%.2f edge=%.2f neighbor=%.2f area=%.2f "
                "method=%s orig_score=%.3f cand_score=%.3f improvement=%.3f "
                "dx=%.2f dy=%.2f shift=%.1fm shift_limit=%.1fm decision=corrected",
                evidence.plot_number,
                conf_result.score,
                conf_result.alignment_quality,
                conf_result.ambiguity_factor,
                conf_result.stability_factor,
                conf_result.edge_factor,
                conf_result.neighbor_factor,
                conf_result.area_factor,
                alignment.method,
                evidence.original_alignment_score,
                evidence.candidate_alignment_score,
                evidence.alignment_improvement,
                alignment.dx_m,
                alignment.dy_m,
                alignment.shift_magnitude_m,
                dynamic_shift_limit,
            )
            return PlotPrediction(
                plot_number=evidence.plot_number,
                status="corrected",
                confidence=round(conf_result.score, 4),
                method_note=conf_result.notes,
                geometry=corrected_geom,
                alignment=alignment,
                confidence_result=conf_result,
                original_alignment_score=evidence.original_alignment_score,
                candidate_alignment_score=evidence.candidate_alignment_score,
                alignment_improvement=evidence.alignment_improvement,
            )

        reason = ",".join(dict.fromkeys(decision_flags))
        logger.debug(
            "flagged plot=%s conf=%.3f orig_score=%.3f cand_score=%.3f "
            "improvement=%.3f required=%.3f shift=%.1fm limit=%.1fm "
            "ambiguity=%.2f required_ambiguity=%.2f edge_support=%.2f "
            "required_edge=%.2f reason=%s",
            evidence.plot_number,
            conf_result.score,
            evidence.original_alignment_score,
            evidence.candidate_alignment_score,
            evidence.alignment_improvement,
            required_improvement,
            alignment.shift_magnitude_m,
            dynamic_shift_limit,
            conf_result.ambiguity_factor,
            required_ambiguity,
            conf_result.edge_evidence.supported_fraction,
            required_edge_support,
            reason,
        )
        return PlotPrediction(
            plot_number=evidence.plot_number,
            status="flagged",
            confidence=round(conf_result.score, 4),
            method_note=(
                f"Flagged: {reason}. "
                f"orig_score={evidence.original_alignment_score:.3f} "
                f"cand_score={evidence.candidate_alignment_score:.3f} "
                f"improvement={evidence.alignment_improvement:.3f} "
                f"required={required_improvement:.3f} "
                f"shift_limit={dynamic_shift_limit:.1f}m. "
                f"{conf_result.notes}"
            ),
            geometry=evidence.geometry,
            alignment=alignment,
            confidence_result=conf_result,
            original_alignment_score=evidence.original_alignment_score,
            candidate_alignment_score=evidence.candidate_alignment_score,
            alignment_improvement=evidence.alignment_improvement,
        )

    def _predict_one_plot(
        self,
        plot_number: str,
        village: VillageData,
        img_src: rasterio.DatasetReader,
        global_shift: Optional[AlignmentResult],
    ) -> PlotPrediction:
        """
        Produce a prediction for a single plot.

        1. Extract image patch from open rasterio dataset.
        2. Optionally extract boundary-hint patch.
        3. Estimate per-plot shift (falls back to global shift in Phase 1).
        4. Estimate confidence from all available signals.
        5. Decide: correct or flag.
        """
        cfg = self.cfg
        geom = village.get_plot_geom(plot_number)
        props = village.get_plot_props(plot_number)

        # --- Extract imagery patch ----------------------------------------
        patch = extract_patch(
            imagery_path=village.imagery_path,
            geom_4326=geom,
            pad_m=cfg.patch_pad_m,
            canny_low=cfg.canny_low,
            canny_high=cfg.canny_high,
            blur_kernel=cfg.blur_kernel,
        )

        # --- Extract boundary hint patch (optional) -----------------------
        bnd_patch = None
        if village.boundaries_path is not None:
            bnd_patch = extract_boundary_patch(
                boundaries_path=village.boundaries_path,
                geom_4326=geom,
                pad_m=cfg.patch_pad_m,
            )

        # --- Estimate alignment -------------------------------------------
        strategies = [
            NCCTemplateStrategy(search_radius_m=cfg.search_radius_m, step_m=cfg.grid_step_m),
            DistanceTransformStrategy(search_radius_m=cfg.search_radius_m, step_m=cfg.grid_step_m * 1.5)
        ]

        alignment = estimate_plot_shift_from_imagery(
            geom_4326=geom,
            patch=patch,
            boundary_patch=bnd_patch,
            global_shift=global_shift,
            max_shift_m=cfg.max_shift_m,
            min_edge_density=cfg.min_edge_density,
            strategies=strategies,
        )

        # --- Estimate confidence ------------------------------------------
        edge_evidence = compute_edge_evidence(patch, alignment)
        original_score, candidate_score, improvement = original_vs_candidate_scores(
            patch, alignment
        )
        conf_result = estimate_confidence(
            alignment=alignment,
            patch=patch,
            map_area_sqm=props.get("map_area_sqm"),
            recorded_area_sqm=props.get("recorded_area_sqm"),
            pot_kharaba_ha=props.get("pot_kharaba_ha"),
            global_shift=global_shift,
            min_confidence=cfg.min_confidence_to_correct,
            area_ratio_low=cfg.area_ratio_low,
            area_ratio_high=cfg.area_ratio_high,
            neighbor_sigma_m=cfg.neighbor_sigma_m,
            confidence_weights=cfg.confidence_weights,
            edge_evidence=edge_evidence,
            max_shift_m=cfg.max_shift_m,
            min_boundary_support=cfg.min_boundary_support,
            ambiguity_min_score_gap=cfg.ambiguity_min_score_gap,
        )

        # --- Decide: correct or flag --------------------------------------
        if conf_result.should_correct and (alignment.dx_m != 0 or alignment.dy_m != 0):
            corrected_geom = apply_shift_to_geom(geom, alignment.dx_m, alignment.dy_m)
            return PlotPrediction(
                plot_number=plot_number,
                status="corrected",
                confidence=round(conf_result.score, 4),
                method_note=conf_result.notes,
                geometry=corrected_geom,
                alignment=alignment,
                confidence_result=conf_result,
                original_alignment_score=original_score,
                candidate_alignment_score=candidate_score,
                alignment_improvement=improvement,
            )
        else:
            reason = (
                "confidence too low"
                if not conf_result.should_correct
                else "zero shift — no correction needed"
            )
            return PlotPrediction(
                plot_number=plot_number,
                status="flagged",
                confidence=round(conf_result.score, 4),
                method_note=f"Flagged: {reason}. {conf_result.notes}",
                geometry=geom,  # original geometry preserved
                alignment=alignment,
                confidence_result=conf_result,
                original_alignment_score=original_score,
                candidate_alignment_score=candidate_score,
                alignment_improvement=improvement,
            )

    @staticmethod
    def _histogram(values: list[float], bins: list[float]) -> str:
        """Return compact histogram counts for fixed [0, 1] confidence bins."""
        if not values:
            return "empty"
        counts = []
        for low, high in zip(bins, bins[1:]):
            count = sum(low <= value < high for value in values)
            if high == bins[-1]:
                count = sum(low <= value <= high for value in values)
            counts.append(f"{low:.1f}-{high:.1f}:{count}")
        return " | ".join(counts)

    def _log_calibration_summary(
        self,
        village_slug: str,
        predictions: list[PlotPrediction],
        elapsed: float,
    ) -> None:
        """Print confidence, ambiguity, and shift summaries after inference."""
        corrected = [p for p in predictions if p.status == "corrected"]
        flagged = [p for p in predictions if p.status == "flagged"]
        confidences = [p.confidence for p in predictions]
        corrected_conf = [p.confidence for p in corrected]
        shifts = [
            p.alignment.shift_magnitude_m
            for p in predictions
            if p.alignment is not None
        ]
        improvements = [p.alignment_improvement for p in predictions]
        ambiguity = [
            p.confidence_result.ambiguity_factor
            for p in predictions
            if p.confidence_result is not None
        ]

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        avg_corr_conf = sum(corrected_conf) / len(corrected_conf) if corrected_conf else 0.0
        avg_shift = sum(shifts) / len(shifts) if shifts else 0.0

        logger.info("=" * 60)
        logger.info("CALIBRATION SUMMARY - %s", village_slug)
        logger.info("=" * 60)
        logger.info("Runtime             : %.1f seconds", elapsed)
        logger.info("Total Plots         : %d", len(predictions))
        logger.info("Corrected Plots     : %d (%.1f%%)", len(corrected), 100 * len(corrected) / max(1, len(predictions)))
        logger.info("Flagged Plots       : %d (%.1f%%)", len(flagged), 100 * len(flagged) / max(1, len(predictions)))
        logger.info("Avg Confidence      : %.3f all | %.3f corrected", avg_conf, avg_corr_conf)
        logger.info("Avg Shift Magnitude : %.2f metres", avg_shift)
        if improvements:
            logger.info(
                "Improvement Dist    : avg=%.3f median=%.3f positive=%d/%d",
                float(np.mean(improvements)),
                float(np.median(improvements)),
                sum(v > 0 for v in improvements),
                len(improvements),
            )
        logger.info("Confidence Hist     : %s", self._histogram(confidences, [0, .2, .4, .6, .8, 1.0]))
        logger.info("Ambiguity Hist      : %s", self._histogram(ambiguity, [0, .2, .4, .6, .8, 1.0]))
        logger.info("=" * 60)

    @staticmethod
    def _to_geodataframe(predictions: list[PlotPrediction]) -> gpd.GeoDataFrame:
        """
        Convert a list of PlotPrediction objects to a contract-shaped GeoDataFrame.

        Returns
        -------
        gpd.GeoDataFrame
            EPSG:4326, columns: plot_number, status, confidence, method_note,
            geometry.
        """
        rows = []
        for p in predictions:
            row: dict = {
                "plot_number": p.plot_number,
                "status": p.status,
                "method_note": p.method_note,
                "geometry": p.geometry,
            }
            if p.status == "corrected":
                row["confidence"] = p.confidence
            else:
                # confidence is technically only required for corrected, but
                # including it (with lower value) aids internal debugging.
                row["confidence"] = p.confidence
            rows.append(row)

        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
        return gdf
