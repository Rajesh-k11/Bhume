"""
alignment.py — Polygon translation alignment against satellite imagery edges.

Architecture
------------
Every public estimator returns an ``AlignmentResult``.  The design uses a
strategy pattern so future transforms (rotation, scale, affine) slot in
without touching the predictor or confidence modules.

Alignment strategies (in priority order):
  1. ``edge_cross_correlation`` – NCC of rendered polygon boundary vs image edges.
  2. ``distance_transform``     – Score candidate shifts by summing distance-
                                  transform values under the polygon perimeter.
  3. ``global_median``          – Village-wide centroid offset from example truths
                                  (fallback when imagery signal is insufficient).
  4. ``no_shift``               – Zero shift, lowest quality (last resort).

All shifts are in metres (local UTM), reprojected to EPSG:4326 at output.
"""

from __future__ import annotations

import logging
import statistics
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from pyproj import Transformer
from shapely.affinity import translate
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shp_transform

from src.vision import BoundaryPatch, ImagePatch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class AlignmentResult:
    """
    Result of one alignment attempt for a single plot.

    Attributes
    ----------
    dx_m, dy_m:
        East/north translation in metres. Positive = east/north.
    method:
        Short tag: ``"ncc_template"``, ``"distance_transform"``,
        ``"global_median"``, ``"global_median_fallback"``, ``"no_shift"``.
    quality:
        Raw evidence quality in [0, 1].  Fed into confidence.py.
    score:
        The raw alignment objective value (higher = better fit, scale
        depends on method).
    search_radius_m:
        The search window radius used (metres).
    notes:
        Human-readable explanation for logs / method_note field.
    candidates:
        Top-N (dx_m, dy_m, score) candidates explored (optional, for debug).
    best_score, second_best_score, top_scores:
        Candidate peak diagnostics.  These are calibration-only signals and
        do not affect the chosen alignment.
    """

    dx_m: float
    dy_m: float
    method: str
    quality: float
    score: float = 0.0
    search_radius_m: float = 0.0
    notes: str = ""
    candidates: List[Tuple[float, float, float]] = field(default_factory=list)
    best_score: float = 0.0
    second_best_score: float = 0.0
    top_scores: List[float] = field(default_factory=list)

    @property
    def shift_magnitude_m(self) -> float:
        """Euclidean length of the shift vector in metres."""
        return float(np.sqrt(self.dx_m ** 2 + self.dy_m ** 2))

    @property
    def score_gap(self) -> float:
        """Difference between the best and second-best candidate scores."""
        return float(max(0.0, self.best_score - self.second_best_score))

    @property
    def score_ratio(self) -> float:
        """Second-best / best score ratio; values near 1 mean ambiguity."""
        if self.best_score <= 0:
            return 1.0
        return float(max(0.0, min(1.0, self.second_best_score / self.best_score)))

    def __str__(self) -> str:
        return (
            f"AlignmentResult(method={self.method}  "
            f"dx={self.dx_m:.2f}m  dy={self.dy_m:.2f}m  "
            f"|shift|={self.shift_magnitude_m:.2f}m  "
            f"quality={self.quality:.3f}  score={self.score:.4f})"
        )


# ---------------------------------------------------------------------------
# UTM helpers
# ---------------------------------------------------------------------------

def _utm_epsg_for_lon(lon: float) -> str:
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone}"


def _geom_to_utm(geom_4326: BaseGeometry) -> Tuple[BaseGeometry, str]:
    lon = geom_4326.centroid.x
    epsg = _utm_epsg_for_lon(lon)
    tf = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    utm = shp_transform(lambda xs, ys, zs=None: tf.transform(xs, ys), geom_4326)
    return utm, epsg


def apply_shift_to_geom(
    geom_4326: BaseGeometry,
    dx_m: float,
    dy_m: float,
) -> BaseGeometry:
    """
    Apply a (dx_m, dy_m) translation to a EPSG:4326 geometry via local UTM.

    Parameters
    ----------
    geom_4326 : Shapely geometry in EPSG:4326.
    dx_m      : East-ward shift in metres.
    dy_m      : North-ward shift in metres.

    Returns
    -------
    Shifted geometry in EPSG:4326.
    """
    lon = geom_4326.centroid.x
    epsg = _utm_epsg_for_lon(lon)
    to_utm = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    to_ll  = Transformer.from_crs(epsg, "EPSG:4326",  always_xy=True)

    utm = shp_transform(lambda xs, ys, zs=None: to_utm.transform(xs, ys), geom_4326)
    shifted = translate(utm, xoff=dx_m, yoff=dy_m)
    return shp_transform(lambda xs, ys, zs=None: to_ll.transform(xs, ys), shifted)


# ---------------------------------------------------------------------------
# Global median shift (Phase 1 baseline)
# ---------------------------------------------------------------------------

def estimate_global_shift(
    plots_4326,
    example_truths_4326,
) -> AlignmentResult:
    """
    Village-wide shift: median centroid offset between official plots and truths.

    Returns AlignmentResult(method='global_median', quality ∝ n_truths).
    Raises ValueError when no matching plots are found.
    """
    lon_rep = example_truths_4326.geometry.iloc[0].centroid.x
    epsg = _utm_epsg_for_lon(lon_rep)
    tf = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)

    dxs: List[float] = []
    dys: List[float] = []

    for pn in example_truths_4326.index:
        if pn not in plots_4326.index:
            continue
        proj = lambda xs, ys, zs=None: tf.transform(xs, ys)  # noqa: E731
        off = shp_transform(proj, plots_4326.loc[pn, "geometry"]).centroid
        tru = shp_transform(proj, example_truths_4326.loc[pn, "geometry"]).centroid
        dxs.append(tru.x - off.x)
        dys.append(tru.y - off.y)

    if not dxs:
        raise ValueError("No overlapping plots between truths and cadastre.")

    mdx = statistics.median(dxs)
    mdy = statistics.median(dys)
    quality = min(0.7, 0.3 + 0.1 * len(dxs))

    logger.info(
        "Global shift from %d truth(s): dx=%.2fm  dy=%.2fm  quality=%.2f",
        len(dxs), mdx, mdy, quality,
    )
    return AlignmentResult(
        dx_m=mdx, dy_m=mdy,
        method="global_median",
        quality=quality,
        score=quality,
        notes=f"Median of {len(dxs)} truth centroid offset(s): dx={mdx:.1f}m dy={mdy:.1f}m",
    )


# ---------------------------------------------------------------------------
# Rendering helpers (polygon → pixel edge template)
# ---------------------------------------------------------------------------

def _render_polygon_boundary(
    poly_px: "PolygonPixelCoords",  # type: ignore[name-defined]
    height: int,
    width: int,
    line_thickness: int = 2,
) -> np.ndarray:
    """
    Draw the polygon exterior as a binary edge template on a (H, W) canvas.

    Returns (H, W) uint8 with 255 on the polygon boundary, 0 elsewhere.
    """
    canvas = np.zeros((height, width), dtype=np.uint8)
    pts = poly_px.exterior.astype(np.int32)
    # close the ring
    if not np.array_equal(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
    for i in range(len(pts) - 1):
        cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 1]),
                 color=255, thickness=line_thickness)
    return canvas


def _distance_transform_score(
    template: np.ndarray,
    edge_map: np.ndarray,
) -> float:
    """
    Score how well *template* (polygon boundary) overlaps *edge_map*.

    Uses the inverse distance transform of the edge map: each template pixel
    gets the distance to the nearest real edge, then we return the mean
    *proximity* score (1 / (1 + distance)).  Score ∈ (0, 1].
    """
    if not np.any(edge_map):
        return 0.0
    inv_dt = cv2.distanceTransform(
        (255 - edge_map).astype(np.uint8), cv2.DIST_L2, 5
    ).astype(np.float32)
    tmask = template > 0
    if not np.any(tmask):
        return 0.0
    dists = inv_dt[tmask]
    return float(np.mean(1.0 / (1.0 + dists)))


# ---------------------------------------------------------------------------
# Strategy: NCC Template Matching
# ---------------------------------------------------------------------------

def _align_ncc_template(
    poly_px,
    patch: ImagePatch,
    search_radius_px: int,
    step_px: int = 2,
) -> Tuple[int, int, float]:
    """
    Estimate (dx_px, dy_px, score) via Normalised Cross-Correlation (NCC).

    Renders the polygon boundary as a binary template, then slides it over
    the fused edge map within the search window and finds the peak NCC score.

    Parameters
    ----------
    poly_px       : PolygonPixelCoords in patch pixel space.
    patch         : The ImagePatch (uses patch.fused_edges).
    search_radius_px : Half-width of the search window in pixels.
    step_px       : Search step size.

    Returns
    -------
    (dx_px, dy_px, ncc_score)
    """
    h, w = patch.shape
    template = _render_polygon_boundary(poly_px, h, w, line_thickness=2)
    edge_map = patch.fused_edges.astype(np.float32) / 255.0
    tmpl_f   = template.astype(np.float32) / 255.0

    if not np.any(template):
        return 0, 0, 0.0

    best_score = -1.0
    best_dx = best_dy = 0

    offsets = range(-search_radius_px, search_radius_px + 1, step_px)

    for dy in offsets:
        for dx in offsets:
            # Shift the template by (dx, dy) and measure overlap
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(
                tmpl_f, M, (w, h), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
            )
            # NCC between shifted template and edge map
            num = float(np.sum(shifted * edge_map))
            denom = float(
                np.sqrt(np.sum(shifted ** 2) * np.sum(edge_map ** 2) + 1e-9)
            )
            score = num / denom

            if score > best_score:
                best_score = score
                best_dx = dx
                best_dy = dy

    return best_dx, best_dy, max(0.0, best_score)


# ---------------------------------------------------------------------------
# Strategy: Distance-Transform Grid Search
# ---------------------------------------------------------------------------

def _align_distance_transform(
    poly_px,
    patch: ImagePatch,
    search_radius_px: int,
    step_px: int = 2,
) -> Tuple[int, int, float, List[Tuple[int, int, float]]]:
    """
    Grid search over (dx, dy) offsets, scoring each candidate by how close
    the shifted polygon boundary falls to real image edges.

    Returns (best_dx_px, best_dy_px, best_score, top5_candidates).
    """
    h, w = patch.shape
    template = _render_polygon_boundary(poly_px, h, w, line_thickness=2)
    edge_map = patch.fused_edges

    if not np.any(template) or not np.any(edge_map):
        return 0, 0, 0.0, []

    # Precompute distance transform once
    inv_dt = cv2.distanceTransform(
        (255 - edge_map).astype(np.uint8), cv2.DIST_L2, 5
    ).astype(np.float32)

    best_score = -1.0
    best_dx = best_dy = 0
    candidates: List[Tuple[int, int, float]] = []
    offsets = range(-search_radius_px, search_radius_px + 1, step_px)

    for dy in offsets:
        for dx in offsets:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted_tmpl = cv2.warpAffine(
                template, M, (w, h), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            tmask = shifted_tmpl > 0
            if not np.any(tmask):
                continue
            dists = inv_dt[tmask]
            score = float(np.mean(1.0 / (1.0 + dists)))
            
            candidates.append((dx, dy, score))
            if score > best_score:
                best_score = score
                best_dx = dx
                best_dy = dy

    top5 = sorted(candidates, key=lambda t: t[2], reverse=True)[:5]
    return best_dx, best_dy, max(0.0, best_score), top5


# ---------------------------------------------------------------------------
# Pixel → Metres conversion
# ---------------------------------------------------------------------------

def _px_to_metres(
    dx_px: float,
    dy_px: float,
    patch: ImagePatch,
) -> Tuple[float, float]:
    """
    Convert a pixel-space (dx, dy) shift to metres using the patch affine
    transform.

    The affine maps (col, row) → (x_crs, y_crs).  For EPSG:3857 the units
    are already metres.  For EPSG:4326 we approximate via 111_320 m/degree.
    """
    aff = patch.transform
    # pixel size: aff.a = x-pixel-size, aff.e = y-pixel-size (negative)
    dx_crs = dx_px * aff.a
    dy_crs = dy_px * aff.e   # aff.e is typically negative (top-down)

    crs_lower = patch.crs.lower()
    if "4326" in crs_lower:
        # approximate degrees → metres at the patch centroid
        dx_m = dx_crs * 111_320
        dy_m = dy_crs * 111_320
    else:
        # assume metric CRS (EPSG:3857 or UTM)
        dx_m = dx_crs
        dy_m = dy_crs

    return float(dx_m), float(dy_m)


# ---------------------------------------------------------------------------
# Strategy base class (extensibility hook)
# ---------------------------------------------------------------------------

class AlignmentStrategy(ABC):
    """
    Abstract base for alignment strategies.

    Subclass this to add rotation, scale, or affine alignment without
    touching ``estimate_plot_shift_from_imagery``.
    """

    @abstractmethod
    def estimate(
        self,
        geom_4326: BaseGeometry,
        patch: ImagePatch,
        global_shift: Optional[AlignmentResult],
        max_shift_m: float,
    ) -> AlignmentResult:
        """Return an AlignmentResult for the given plot."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short tag for the method field."""


class NCCTemplateStrategy(AlignmentStrategy):
    """Translation via Normalised Cross-Correlation of polygon boundary vs edges."""

    name = "ncc_template"

    def __init__(self, search_radius_m: float = 12.0, step_m: float = 1.0) -> None:
        self.search_radius_m = search_radius_m
        self.step_m = step_m

    def estimate(
        self,
        geom_4326: BaseGeometry,
        patch: ImagePatch,
        global_shift: Optional[AlignmentResult],
        max_shift_m: float,
    ) -> AlignmentResult:
        if patch.poly_px is None:
            return _fallback(global_shift, "ncc_template: no poly_px")

        # Convert search radius to pixels
        px_size_m = abs(patch.transform.a) or 0.6
        search_px = max(1, int(self.search_radius_m / px_size_m))
        step_px   = max(1, int(self.step_m / px_size_m))

        dx_px, dy_px, score = _align_ncc_template(
            patch.poly_px, patch, search_px, step_px
        )
        dx_m, dy_m = _px_to_metres(dx_px, dy_px, patch)

        shift_mag = np.sqrt(dx_m ** 2 + dy_m ** 2)
        if shift_mag > max_shift_m:
            logger.debug("NCC shift %.1fm exceeds max %.1fm — fallback.", shift_mag, max_shift_m)
            return _fallback(global_shift, f"ncc_template: shift {shift_mag:.1f}m > max")

        # Quality: NCC score scaled to [0, 0.9] (imagery-based > global)
        quality = min(0.9, score * 1.2)

        return AlignmentResult(
            dx_m=dx_m, dy_m=dy_m,
            method=self.name,
            quality=quality,
            score=score,
            search_radius_m=self.search_radius_m,
            notes=(
                f"NCC: dx_px={dx_px}  dy_px={dy_px}  "
                f"ncc={score:.4f}  |shift|={shift_mag:.2f}m"
            ),
        )


class DistanceTransformStrategy(AlignmentStrategy):
    """Translation via distance-transform proximity scoring."""

    name = "distance_transform"

    def __init__(self, search_radius_m: float = 12.0, step_m: float = 1.5) -> None:
        self.search_radius_m = search_radius_m
        self.step_m = step_m

    def estimate(
        self,
        geom_4326: BaseGeometry,
        patch: ImagePatch,
        global_shift: Optional[AlignmentResult],
        max_shift_m: float,
    ) -> AlignmentResult:
        if patch.poly_px is None:
            return _fallback(global_shift, "dist_tf: no poly_px")

        px_size_m = abs(patch.transform.a) or 0.6
        search_px = max(1, int(self.search_radius_m / px_size_m))
        step_px   = max(1, int(self.step_m / px_size_m))

        dx_px, dy_px, score, top5 = _align_distance_transform(
            patch.poly_px, patch, search_px, step_px
        )
        dx_m, dy_m = _px_to_metres(dx_px, dy_px, patch)
        shift_mag = np.sqrt(dx_m ** 2 + dy_m ** 2)

        if shift_mag > max_shift_m:
            return _fallback(global_shift, f"dist_tf: shift {shift_mag:.1f}m > max")

        quality = min(0.85, score * 1.1)
        candidates_m = [
            (_px_to_metres(d[0], d[1], patch) + (d[2],)) for d in top5  # type: ignore[operator]
        ]
        cands = [(float(c[0]), float(c[1]), float(c[2])) for c in candidates_m]
        top_scores = [float(c[2]) for c in cands]
        second_best = top_scores[1] if len(top_scores) > 1 else 0.0

        return AlignmentResult(
            dx_m=dx_m, dy_m=dy_m,
            method=self.name,
            quality=quality,
            score=score,
            search_radius_m=self.search_radius_m,
            notes=(
                f"DT: dx_px={dx_px}  dy_px={dy_px}  "
                f"prox={score:.4f}  |shift|={shift_mag:.2f}m"
            ),
            candidates=cands,
            best_score=float(score),
            second_best_score=second_best,
            top_scores=top_scores,
        )


# ---------------------------------------------------------------------------
# Fallback helper
# ---------------------------------------------------------------------------

def _fallback(
    global_shift: Optional[AlignmentResult],
    reason: str,
) -> AlignmentResult:
    if global_shift is not None:
        return AlignmentResult(
            dx_m=global_shift.dx_m,
            dy_m=global_shift.dy_m,
            method="global_median_fallback",
            quality=global_shift.quality * 0.7,
            score=global_shift.score * 0.7,
            notes=f"Fallback ({reason}) → global_median.",
        )
    return AlignmentResult(
        dx_m=0.0, dy_m=0.0,
        method="no_shift",
        quality=0.0,
        score=0.0,
        notes=f"No alignment ({reason}); no global shift available.",
    )


# ---------------------------------------------------------------------------
# Main per-plot estimator
# ---------------------------------------------------------------------------

# Default strategy chain: try NCC first, then DT, then global
_DEFAULT_STRATEGIES: List[AlignmentStrategy] = [
    NCCTemplateStrategy(search_radius_m=12.0, step_m=1.0),
    DistanceTransformStrategy(search_radius_m=12.0, step_m=1.5),
]


def estimate_plot_shift_from_imagery(
    geom_4326: BaseGeometry,
    patch: Optional[ImagePatch],
    boundary_patch: Optional[BoundaryPatch],
    global_shift: Optional[AlignmentResult],
    max_shift_m: float = 100.0,
    min_edge_density: float = 0.05,
    strategies: Optional[List[AlignmentStrategy]] = None,
) -> AlignmentResult:
    """
    Estimate a per-plot translation using edge features in the satellite image.

    Tries each strategy in *strategies* (default: NCC → distance transform).
    Falls back to *global_shift* when imagery signal is insufficient or all
    imagery-based strategies fail.

    Parameters
    ----------
    geom_4326:
        Official plot geometry in EPSG:4326.
    patch:
        Satellite image patch from vision.extract_patch, or None.
    boundary_patch:
        Boundary-hint crop (optional, currently used for edge fusion in vision).
    global_shift:
        Village-wide shift to fall back to.
    max_shift_m:
        Shifts larger than this are rejected (metres).
    min_edge_density:
        Minimum patch edge density required to attempt imagery alignment.
    strategies:
        Override the default [NCC, DistanceTransform] chain.

    Returns
    -------
    AlignmentResult
    """
    if strategies is None:
        strategies = _DEFAULT_STRATEGIES

    # Guard: no patch
    if patch is None:
        return _fallback(global_shift, "no image patch")

    # Guard: featureless patch
    if patch.edge_density < min_edge_density:
        logger.debug(
            "Edge density %.4f < threshold %.4f — skipping imagery alignment.",
            patch.edge_density, min_edge_density,
        )
        return _fallback(global_shift, f"edge_density={patch.edge_density:.3f} < {min_edge_density}")

    # Try each strategy; keep the highest-quality result
    best: Optional[AlignmentResult] = None
    for strategy in strategies:
        try:
            result = strategy.estimate(geom_4326, patch, global_shift, max_shift_m)
            logger.debug("Strategy %s → %s", strategy.name, result)
            if best is None or result.quality > best.quality:
                best = result
        except Exception as exc:
            logger.warning("Strategy %s raised %s — skipped.", strategy.name, exc)

    if best is not None and best.method not in ("no_shift", "global_median_fallback"):
        return best

    # All imagery strategies failed or gave low quality
    return _fallback(global_shift, "all imagery strategies deferred to fallback")
