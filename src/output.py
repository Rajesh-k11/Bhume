"""
output.py — Write contract-valid predictions.geojson.

Responsibilities:
  - Validate required columns and confidence range.
  - Ensure CRS is EPSG:4326.
  - Write a FeatureCollection GeoJSON with exactly the fields the contract
    requires: plot_number, status, confidence (corrected only), method_note,
    geometry.
  - Optionally produce a summary report to stdout.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import geopandas as gpd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def write_predictions(
    predictions: gpd.GeoDataFrame,
    output_path: str | Path,
    pretty: bool = False,
) -> Path:
    """
    Write *predictions* to a contract-valid ``predictions.geojson``.

    Parameters
    ----------
    predictions:
        GeoDataFrame with at minimum ``plot_number``, ``status``, and
        ``geometry`` columns.  Corrected plots must also carry ``confidence``
        in [0, 1].
    output_path:
        Destination file path (the directory must already exist).
    pretty:
        If True, write indented JSON for readability (larger file).

    Returns
    -------
    Path
        Absolute path to the written file.

    Raises
    ------
    ValueError
        If required columns are missing or confidence values are out of range.
    """
    out = Path(output_path).resolve()

    # ---- Validate ---------------------------------------------------------
    violations = _validate(predictions)
    if violations:
        msg = "Prediction validation failed:\n" + "\n".join(f"  • {v}" for v in violations)
        raise ValueError(msg)

    # ---- Normalise CRS ----------------------------------------------------
    gdf = predictions.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
        logger.warning("Predictions GeoDataFrame had no CRS — set to EPSG:4326.")
    elif gdf.crs.to_epsg() != 4326:
        logger.info("Reprojecting predictions from %s → EPSG:4326.", gdf.crs)
        gdf = gdf.to_crs("EPSG:4326")

    # ---- Select only contract columns ------------------------------------
    keep = [c for c in ("plot_number", "status", "confidence", "method_note", "geometry")
            if c in gdf.columns]
    gdf = gdf[keep]

    # ---- Serialise -------------------------------------------------------
    geojson_str = gdf.to_json()
    if pretty:
        geojson_str = json.dumps(json.loads(geojson_str), indent=2)

    out.write_text(geojson_str, encoding="utf-8")
    logger.info("Wrote %d predictions → %s", len(gdf), out)
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate(gdf: gpd.GeoDataFrame) -> list[str]:
    """
    Return a list of contract violation strings (empty = valid).
    """
    issues: list[str] = []

    required = {"plot_number", "status", "geometry"}
    missing = required - set(gdf.columns)
    if missing:
        issues.append(f"Missing required columns: {sorted(missing)}")
        return issues  # can't proceed

    bad_status = gdf[~gdf["status"].isin({"corrected", "flagged"})]
    if len(bad_status) > 0:
        sample = bad_status["plot_number"].head(3).tolist()
        issues.append(
            f"{len(bad_status)} rows have invalid status (sample: {sample})"
        )

    corrected = gdf[gdf["status"] == "corrected"]
    if "confidence" not in gdf.columns:
        if len(corrected) > 0:
            issues.append(
                f"{len(corrected)} corrected rows but no 'confidence' column."
            )
    else:
        bad_conf = corrected[
            corrected["confidence"].isna()
            | (corrected["confidence"] < 0)
            | (corrected["confidence"] > 1)
        ]
        if len(bad_conf) > 0:
            sample = bad_conf["plot_number"].head(3).tolist()
            issues.append(
                f"{len(bad_conf)} corrected rows have confidence outside [0,1] "
                f"or null (sample: {sample})"
            )

    null_geom = gdf[gdf["geometry"].isna() | gdf["geometry"].is_empty]
    if len(null_geom) > 0:
        sample = null_geom["plot_number"].head(3).tolist()
        issues.append(
            f"{len(null_geom)} rows have null/empty geometry (sample: {sample})"
        )

    return issues


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def print_summary(predictions: gpd.GeoDataFrame, village_slug: str = "") -> None:
    """
    Print a concise summary of the predictions to stdout.

    Parameters
    ----------
    predictions:
        The GeoDataFrame returned by ``write_predictions`` (or the predictor).
    village_slug:
        Optional village name for the header.
    """
    n_total = len(predictions)
    n_corrected = int((predictions["status"] == "corrected").sum())
    n_flagged = int((predictions["status"] == "flagged").sum())

    header = f"=== Prediction Summary: {village_slug or 'village'} ==="
    print(header)
    print(f"  Total plots predicted : {n_total}")
    print(f"  Corrected             : {n_corrected} ({100*n_corrected/max(n_total,1):.1f}%)")
    print(f"  Flagged               : {n_flagged} ({100*n_flagged/max(n_total,1):.1f}%)")

    if "confidence" in predictions.columns:
        corrected_df = predictions[predictions["status"] == "corrected"]
        if len(corrected_df) > 0:
            confs = corrected_df["confidence"].dropna()
            print(f"  Confidence (corrected): min={confs.min():.3f}  "
                  f"median={confs.median():.3f}  max={confs.max():.3f}")
    print()
