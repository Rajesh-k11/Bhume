"""
confidence.py — Calibration-oriented confidence estimation.

Confidence is a belief score, not the correction threshold itself.  This
module converts measurable evidence into continuous terms in [0, 1], combines
them with configurable weights, then applies sanity gates that can lower the
score or flag unsupported corrections.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import cv2
import numpy as np

from src.alignment import AlignmentResult
from src.vision import ImagePatch

logger = logging.getLogger(__name__)


@dataclass
class EdgeEvidence:
    """Boundary-support diagnostics measured on the corrected polygon outline."""

    score: float
    perimeter_support: float
    avg_proximity: float
    supported_fraction: float
    mean_distance_px: float
    notes: str = ""


@dataclass
class StabilityEvidence:
    """Translation stability of top alignment candidates."""

    score: float
    std_dx_m: float
    std_dy_m: float
    avg_pairwise_m: float
    covariance_xy: float


@dataclass
class AmbiguityEvidence:
    """Peak sharpness / ambiguity diagnostics from candidate objective scores."""

    score: float
    best_score: float
    second_best_score: float
    score_gap: float
    score_ratio: float
    entropy: float


@dataclass
class ConfidenceResult:
    """Confidence breakdown for one plot."""

    score: float
    should_correct: bool
    alignment_quality: float
    edge_factor: float
    stability_factor: float
    neighbor_factor: float
    area_factor: float
    ambiguity_factor: float
    weighted_score: float
    sanity_multiplier: float
    edge_evidence: EdgeEvidence
    stability_evidence: StabilityEvidence
    ambiguity_evidence: AmbiguityEvidence
    sanity_flags: list[str] = field(default_factory=list)
    notes: str = ""


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in weights.values())
    if total <= 0:
        return {
            "alignment_quality": 0.45,
            "translation_stability": 0.20,
            "edge_evidence": 0.15,
            "neighbor_consistency": 0.10,
            "area_consistency": 0.10,
        }
    return {k: max(0.0, float(v)) / total for k, v in weights.items()}


def _shift_px(alignment: AlignmentResult, patch: ImagePatch) -> tuple[float, float]:
    px_size_x = abs(patch.transform.a) or 1.0
    px_size_y = abs(patch.transform.e) or px_size_x
    dx_px = alignment.dx_m / px_size_x
    dy_px = -alignment.dy_m / px_size_y
    return float(dx_px), float(dy_px)


def compute_edge_evidence(
    patch: Optional[ImagePatch],
    alignment: AlignmentResult,
    support_distance_px: float = 2.0,
) -> EdgeEvidence:
    """
    Measure how much of the proposed boundary is backed by detected imagery edges.

    The evidence uses the shifted polygon perimeter, not raw patch edge density:
    - fraction of boundary pixels within ``support_distance_px`` of an edge,
    - average distance-transform proximity along the boundary,
    - mean distance to nearest edge.
    """
    if patch is None or patch.poly_px is None:
        return EdgeEvidence(0.35, 0.0, 0.0, 0.0, float("inf"), "no patch/poly")

    h, w = patch.shape
    edge_map = patch.fused_edges
    if not np.any(edge_map):
        return EdgeEvidence(0.20, 0.0, 0.0, 0.0, float("inf"), "no edges")

    dx_px, dy_px = _shift_px(alignment, patch)
    pts = patch.poly_px.exterior.astype(np.float32).copy()
    pts[:, 0] += dx_px
    pts[:, 1] += dy_px
    pts_i = np.rint(pts).astype(np.int32)
    if len(pts_i) < 2:
        return EdgeEvidence(0.30, 0.0, 0.0, 0.0, float("inf"), "too few boundary points")

    boundary = np.zeros((h, w), dtype=np.uint8)
    for start, end in zip(pts_i, np.vstack([pts_i[1:], pts_i[:1]])):
        cv2.line(boundary, tuple(start), tuple(end), color=255, thickness=1)

    mask = boundary > 0
    if not np.any(mask):
        return EdgeEvidence(0.30, 0.0, 0.0, 0.0, float("inf"), "boundary outside patch")

    dist = cv2.distanceTransform((255 - edge_map).astype(np.uint8), cv2.DIST_L2, 5)
    boundary_dists = dist[mask]
    supported = boundary_dists <= support_distance_px
    supported_fraction = float(np.mean(supported))
    avg_proximity = float(np.mean(1.0 / (1.0 + boundary_dists)))
    mean_distance = float(np.mean(boundary_dists))

    # Reward actual perimeter support more than generic proximity.
    score = _clip01(0.65 * supported_fraction + 0.35 * avg_proximity)
    return EdgeEvidence(
        score=score,
        perimeter_support=supported_fraction,
        avg_proximity=avg_proximity,
        supported_fraction=supported_fraction,
        mean_distance_px=mean_distance,
        notes=(
            f"boundary_support={supported_fraction:.2f} "
            f"avg_prox={avg_proximity:.2f} mean_dt={mean_distance:.2f}px"
        ),
    )


def boundary_alignment_score(
    patch: Optional[ImagePatch],
    alignment: AlignmentResult,
) -> float:
    """
    Score the projected boundary for a specific translation against image edges.

    This mirrors the distance-transform evidence used by the alignment search,
    and is intentionally used only for decision gating/calibration.
    """
    if patch is None:
        return 0.0
    return compute_edge_evidence(patch, alignment).avg_proximity


def original_vs_candidate_scores(
    patch: Optional[ImagePatch],
    alignment: AlignmentResult,
) -> tuple[float, float, float]:
    """Return original score, candidate score, and candidate improvement."""
    original = AlignmentResult(
        dx_m=0.0,
        dy_m=0.0,
        method="official_original",
        quality=alignment.quality,
    )
    original_score = boundary_alignment_score(patch, original)
    candidate_score = boundary_alignment_score(patch, alignment)
    return original_score, candidate_score, candidate_score - original_score


def compute_ambiguity_evidence(
    alignment: AlignmentResult,
    min_score_gap: float = 0.03,
) -> AmbiguityEvidence:
    """Estimate peak sharpness from best/second/top candidate scores."""
    scores = [float(s) for s in alignment.top_scores if s is not None]
    best = float(alignment.best_score or alignment.score or (scores[0] if scores else 0.0))
    second = float(alignment.second_best_score or (scores[1] if len(scores) > 1 else 0.0))

    if best <= 0 or len(scores) < 2:
        return AmbiguityEvidence(0.75, best, second, max(0.0, best - second), 0.0, 0.0)

    gap = max(0.0, best - second)
    ratio = _clip01(second / best)

    arr = np.array(scores[:5], dtype=np.float64)
    arr = arr - arr.min()
    if arr.sum() <= 0:
        entropy = 1.0
    else:
        probs = arr / arr.sum()
        entropy = float(-(probs * np.log(probs + 1e-12)).sum() / math.log(len(probs)))

    gap_score = _clip01(gap / max(min_score_gap, 1e-6))
    ratio_score = 1.0 - ratio
    entropy_score = 1.0 - entropy
    score = _clip01(0.50 * gap_score + 0.35 * ratio_score + 0.15 * entropy_score)
    return AmbiguityEvidence(score, best, second, gap, ratio, entropy)


def compute_translation_stability(alignment: AlignmentResult) -> StabilityEvidence:
    """
    Measure spatial spread of the top candidate translations.

    Tight clusters imply a stable optimum; scattered candidates imply that many
    shifts explain the same edges and confidence should fall.
    """
    candidates = alignment.candidates or []
    if len(candidates) < 2:
        return StabilityEvidence(0.75, 0.0, 0.0, 0.0, 0.0)

    dxs = np.array([c[0] for c in candidates], dtype=np.float64)
    dys = np.array([c[1] for c in candidates], dtype=np.float64)
    std_dx = float(np.std(dxs))
    std_dy = float(np.std(dys))
    covariance = float(np.cov(dxs, dys)[0, 1]) if len(candidates) > 2 else 0.0

    pairwise = [
        math.hypot(a[0] - b[0], a[1] - b[1])
        for a, b in combinations(candidates, 2)
    ]
    avg_pairwise = float(np.mean(pairwise)) if pairwise else 0.0

    spread = math.sqrt(std_dx**2 + std_dy**2)
    score = _clip01(math.exp(-spread / 8.0) * math.exp(-avg_pairwise / 20.0))
    return StabilityEvidence(score, std_dx, std_dy, avg_pairwise, covariance)


def _area_factor(
    map_area_sqm: Optional[float],
    recorded_area_sqm: Optional[float],
    pot_kharaba_ha: Optional[float],
    low: float = 0.5,
    high: float = 2.0,
) -> float:
    if map_area_sqm is None or recorded_area_sqm is None:
        return 0.70

    total_recorded = float(recorded_area_sqm) + float(pot_kharaba_ha or 0.0) * 10_000
    if total_recorded <= 0:
        return 0.60

    ratio = float(map_area_sqm) / total_recorded
    if low <= ratio <= high:
        return _clip01(1.0 - 0.20 * min(1.0, abs(math.log(max(ratio, 1e-6)))))

    nearest = low if ratio < low else high
    log_distance = abs(math.log(max(ratio, 1e-6) / nearest))
    return _clip01(0.75 * math.exp(-log_distance))


def _neighbor_consistency_from_shifts(
    alignment: AlignmentResult,
    neighbor_shifts: Optional[Sequence[tuple[float, float]]],
    sigma_m: float,
) -> float:
    if not neighbor_shifts:
        return 0.70

    dists = [
        math.hypot(alignment.dx_m - dx, alignment.dy_m - dy)
        for dx, dy in neighbor_shifts
    ]
    median_dist = float(np.median(dists))
    agreement = math.exp(-median_dist / max(sigma_m, 1e-6))
    # Avoid letting neighbors dominate: this is probabilistic evidence only.
    return _clip01(0.25 + 0.75 * agreement)


def estimate_confidence(
    alignment: AlignmentResult,
    patch: Optional[ImagePatch],
    map_area_sqm: Optional[float],
    recorded_area_sqm: Optional[float],
    pot_kharaba_ha: Optional[float],
    global_shift: Optional[AlignmentResult],
    min_confidence: float = 0.30,
    area_ratio_low: float = 0.5,
    area_ratio_high: float = 2.0,
    neighbor_sigma_m: float = 20.0,
    confidence_weights: Optional[dict[str, float]] = None,
    neighbor_shifts: Optional[Sequence[tuple[float, float]]] = None,
    edge_evidence: Optional[EdgeEvidence] = None,
    max_shift_m: float = 100.0,
    min_boundary_support: float = 0.18,
    ambiguity_min_score_gap: float = 0.03,
) -> ConfidenceResult:
    """
    Combine calibrated evidence terms using a weighted arithmetic mean.

    Thresholding is deliberately separate: the returned score is the belief
    estimate, and ``should_correct`` simply compares it to ``min_confidence``.
    """
    weights = _normalise_weights(confidence_weights or {})
    aq = _clip01(float(alignment.quality))
    edge = edge_evidence or compute_edge_evidence(patch, alignment)
    stability = compute_translation_stability(alignment)
    ambiguity = compute_ambiguity_evidence(alignment, min_score_gap=ambiguity_min_score_gap)
    neigh = _neighbor_consistency_from_shifts(alignment, neighbor_shifts, neighbor_sigma_m)
    af = _area_factor(
        map_area_sqm, recorded_area_sqm, pot_kharaba_ha,
        low=area_ratio_low, high=area_ratio_high,
    )

    weighted_score = (
        weights.get("alignment_quality", 0.0) * aq
        + weights.get("translation_stability", 0.0) * stability.score
        + weights.get("edge_evidence", 0.0) * edge.score
        + weights.get("neighbor_consistency", 0.0) * neigh
        + weights.get("area_consistency", 0.0) * af
    )

    sanity_flags: list[str] = []
    sanity_multiplier = 1.0

    if alignment.shift_magnitude_m > max_shift_m:
        sanity_flags.append("shift_exceeds_limit")
        sanity_multiplier *= 0.25
    if alignment.method in {"no_shift", "global_median_fallback"}:
        sanity_flags.append(f"fallback_method={alignment.method}")
        sanity_multiplier *= 0.85
    if edge.supported_fraction < min_boundary_support:
        sanity_flags.append("weak_boundary_support")
        sanity_multiplier *= 0.75
    if ambiguity.score < 0.35:
        sanity_flags.append("ambiguous_peak")
        sanity_multiplier *= 0.70
    if edge_evidence is None and (patch is None or patch.edge_density < 0.01):
        sanity_flags.append("low_image_structure")
        sanity_multiplier *= 0.75

    # Ambiguity is a first-class calibration feature.  Use it as a smooth gate
    # rather than another multiplicative evidence term in the weighted mean.
    ambiguity_gate = 0.55 + 0.45 * ambiguity.score
    score = _clip01(weighted_score * sanity_multiplier * ambiguity_gate)
    should_correct = score >= min_confidence

    notes = (
        f"method={alignment.method} conf={score:.3f} "
        f"align_q={aq:.2f} ambiguity={ambiguity.score:.2f} "
        f"stab={stability.score:.2f} edge={edge.score:.2f} "
        f"neigh={neigh:.2f} area={af:.2f} "
        f"shift={alignment.shift_magnitude_m:.1f}m"
    )
    if sanity_flags:
        notes += " flags=" + ",".join(sanity_flags)

    logger.debug("Confidence: %s", notes)
    return ConfidenceResult(
        score=score,
        should_correct=should_correct,
        alignment_quality=aq,
        edge_factor=edge.score,
        stability_factor=stability.score,
        neighbor_factor=neigh,
        area_factor=af,
        ambiguity_factor=ambiguity.score,
        weighted_score=weighted_score,
        sanity_multiplier=sanity_multiplier,
        edge_evidence=edge,
        stability_evidence=stability,
        ambiguity_evidence=ambiguity,
        sanity_flags=sanity_flags,
        notes=notes,
    )
