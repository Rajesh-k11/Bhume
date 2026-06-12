"""
Configuration constants for the BhuMe boundary correction pipeline.

All tunable parameters live here so the rest of the code stays
free of hard-coded magic numbers.  For village-level overrides,
pass a Config instance when constructing the Predictor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Filesystem defaults
# ---------------------------------------------------------------------------

#: Root of the project (the d:\Bhume directory).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

#: Where village bundles live (Malatavadi/, Vadnerbhairav/, …).
DATA_ROOT: Path = PROJECT_ROOT

#: Path to the starter-kit's bhume package so we can borrow its geo helpers.
STARTER_KIT_ROOT: Path = PROJECT_ROOT / "bhume-starter-kit"


# ---------------------------------------------------------------------------
# Patch extraction
# ---------------------------------------------------------------------------

#: Metres of padding around each plot when cropping the satellite image.
PATCH_PAD_M: float = 30.0

#: Maximum imagery patch dimension (pixels) before we skip processing.
MAX_PATCH_PX: int = 2048


# ---------------------------------------------------------------------------
# Edge / vision
# ---------------------------------------------------------------------------

#: Canny low threshold for edge detection.
CANNY_LOW: int = 30

#: Canny high threshold for edge detection.
CANNY_HIGH: int = 80

#: Gaussian blur kernel size (must be odd) applied before Canny.
BLUR_KERNEL: int = 3


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

#: Maximum translation (metres) we'll accept from any local correction method.
#: Corrections larger than this are considered unreliable and the plot is flagged.
MAX_SHIFT_M: float = 100.0

#: Minimum edge-pixel density inside the candidate window to consider a
#: template-match result trustworthy.
MIN_EDGE_DENSITY: float = 0.05

#: Search radius for local template matching (metres).
SEARCH_RADIUS_M: float = 12.0

#: Grid search step size (metres).
GRID_STEP_M: float = 1.0


# ---------------------------------------------------------------------------
# Confidence thresholds
# ---------------------------------------------------------------------------

#: A correction with confidence below this is demoted to "flagged".
MIN_CONFIDENCE_TO_CORRECT: float = 0.30

#: Area-ratio window: if map_area / recorded_area falls outside this range,
#: add a confidence penalty (the polygon is suspicious).
AREA_RATIO_LOW: float = 0.5
AREA_RATIO_HIGH: float = 2.0

#: Exponential decay scale for neighbor consistency.
NEIGHBOR_SIGMA_M: float = 20.0

#: Radius for local shift agreement evidence among nearby plots.
NEIGHBOR_RADIUS_M: float = 90.0

#: Maximum number of nearby plots used for local shift agreement.
NEIGHBOR_MAX_COUNT: int = 12

#: Weighted arithmetic confidence terms.  Keys match ConfidenceResult fields.
CONFIDENCE_WEIGHTS: dict[str, float] = {
    "alignment_quality": 0.45,
    "translation_stability": 0.20,
    "edge_evidence": 0.15,
    "neighbor_consistency": 0.10,
    "area_consistency": 0.10,
}

#: If the best and second-best alignment scores are closer than this, treat
#: the peak as ambiguous and reduce confidence.
AMBIGUITY_MIN_SCORE_GAP: float = 0.03

#: Boundary support below this value is considered weak imagery evidence.
MIN_BOUNDARY_SUPPORT: float = 0.18

#: Minimum evidence gain required before moving a parcel boundary.  This is
#: compared against the candidate score minus the original official score.
MIN_ALIGNMENT_IMPROVEMENT: float = 0.035

#: If the official geometry already scores at least this well, require the
#: candidate to clear an additional safeguard margin.
OFFICIAL_GOOD_ENOUGH_SCORE: float = 0.55

#: Extra improvement required when the official geometry is already plausible.
OFFICIAL_GOOD_ENOUGH_MARGIN: float = 0.025

#: Dynamic shift cap as a fraction of equivalent parcel radius.
SHIFT_RADIUS_FRACTION: float = 0.30

#: Small parcels require more evidence; this area defines where that penalty
#: fades out.  It is based on observable parcel size, not village identity.
SMALL_PARCEL_AREA_SQM: float = 1_000.0

#: Maximum extra improvement required for very small parcels.
SMALL_PARCEL_IMPROVEMENT_BONUS: float = 0.025

#: Minimum ambiguity score required for large/open parcels.
MIN_AMBIGUITY_SCORE_TO_CORRECT: float = 0.20

#: Additional ambiguity strictness for very small parcels.
SMALL_PARCEL_AMBIGUITY_BONUS: float = 0.20

#: Additional edge-support strictness for very small parcels.
SMALL_PARCEL_EDGE_SUPPORT_BONUS: float = 0.12


# ---------------------------------------------------------------------------
# Scoring / output
# ---------------------------------------------------------------------------

#: IoU threshold used by the scorer to call a corrected plot "accurate".
ACC_IOU_THRESHOLD: float = 0.5


# ---------------------------------------------------------------------------
# Dataclass wrapper (for per-run overrides)
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """
    Runtime configuration for one pipeline run.

    Instantiate with defaults and override individual fields as needed:

        cfg = Config(patch_pad_m=50.0, min_confidence_to_correct=0.4)
    """

    # Filesystem
    data_root: Path = field(default_factory=lambda: DATA_ROOT)
    starter_kit_root: Path = field(default_factory=lambda: STARTER_KIT_ROOT)

    # Patch
    patch_pad_m: float = PATCH_PAD_M
    max_patch_px: int = MAX_PATCH_PX

    # Vision
    canny_low: int = CANNY_LOW
    canny_high: int = CANNY_HIGH
    blur_kernel: int = BLUR_KERNEL

    # Alignment
    max_shift_m: float = MAX_SHIFT_M
    min_edge_density: float = MIN_EDGE_DENSITY
    search_radius_m: float = SEARCH_RADIUS_M
    grid_step_m: float = GRID_STEP_M

    # Confidence
    min_confidence_to_correct: float = MIN_CONFIDENCE_TO_CORRECT
    area_ratio_low: float = AREA_RATIO_LOW
    area_ratio_high: float = AREA_RATIO_HIGH
    neighbor_sigma_m: float = NEIGHBOR_SIGMA_M
    neighbor_radius_m: float = NEIGHBOR_RADIUS_M
    neighbor_max_count: int = NEIGHBOR_MAX_COUNT
    confidence_weights: dict[str, float] = field(default_factory=lambda: CONFIDENCE_WEIGHTS.copy())
    ambiguity_min_score_gap: float = AMBIGUITY_MIN_SCORE_GAP
    min_boundary_support: float = MIN_BOUNDARY_SUPPORT
    min_alignment_improvement: float = MIN_ALIGNMENT_IMPROVEMENT
    official_good_enough_score: float = OFFICIAL_GOOD_ENOUGH_SCORE
    official_good_enough_margin: float = OFFICIAL_GOOD_ENOUGH_MARGIN
    shift_radius_fraction: float = SHIFT_RADIUS_FRACTION
    small_parcel_area_sqm: float = SMALL_PARCEL_AREA_SQM
    small_parcel_improvement_bonus: float = SMALL_PARCEL_IMPROVEMENT_BONUS
    min_ambiguity_score_to_correct: float = MIN_AMBIGUITY_SCORE_TO_CORRECT
    small_parcel_ambiguity_bonus: float = SMALL_PARCEL_AMBIGUITY_BONUS
    small_parcel_edge_support_bonus: float = SMALL_PARCEL_EDGE_SUPPORT_BONUS
