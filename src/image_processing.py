"""
image_processing.py — Field boundary detection pipeline.

Phase 4 responsibilities:
  - Convert RGB imagery to grayscale.
  - Apply optional Gaussian blur (noise reduction before edge detection).
  - Compute Canny edge maps at configurable thresholds.
  - Extract and filter contours from the edge map.
  - Optionally fuse pre-computed boundary hints (boundaries.tif) as a
    secondary signal to reinforce or fill gaps in imagery-derived edges.
  - Return a structured EdgeMap object consumed by alignment.py.

Design principle
----------------
All functions operate on NumPy arrays (no file I/O here).  The caller
(vision.py / predictor.py) is responsible for opening rasters and passing
the raw pixel data.  This keeps the processing logic testable in isolation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Contour:
    """
    A single extracted contour from an edge map.

    Attributes
    ----------
    points:
        (N, 1, 2) int32 array as returned by cv2.findContours.
    area_px:
        Contour area in pixels (from cv2.contourArea).
    perimeter_px:
        Contour perimeter in pixels.
    bbox_px:
        (x, y, w, h) bounding rectangle in pixels.
    is_closed:
        True when the contour forms a closed loop (perimeter > 0 and
        area / (perimeter^2 / 4π) is close to a plausible shape).
    """

    points: np.ndarray
    area_px: float
    perimeter_px: float
    bbox_px: Tuple[int, int, int, int]
    is_closed: bool

    @property
    def centroid_px(self) -> Tuple[float, float]:
        """(cx, cy) centroid in pixel space."""
        M = cv2.moments(self.points)
        if M["m00"] == 0:
            x0, y0, w, h = self.bbox_px
            return float(x0 + w / 2), float(y0 + h / 2)
        return M["m10"] / M["m00"], M["m01"] / M["m00"]

    @property
    def compactness(self) -> float:
        """
        Shape compactness = 4π × area / perimeter².

        Circle = 1.0, elongated shapes < 1.0.
        Returns 0.0 when perimeter is 0.
        """
        if self.perimeter_px <= 0:
            return 0.0
        return float(4 * np.pi * self.area_px / (self.perimeter_px ** 2))


@dataclass
class EdgeMap:
    """
    All edge/boundary signals derived from one image patch.

    Attributes
    ----------
    gray:
        (H, W) uint8 grayscale image.
    blurred:
        (H, W) uint8 Gaussian-blurred grayscale (pre-Canny input).
    canny:
        (H, W) uint8 Canny edge map (values 0 or 255).
    gradient_mag:
        (H, W) float32 Sobel gradient magnitude.
    gradient_dir:
        (H, W) float32 gradient direction in radians [-π, π].
    boundary_hint:
        (H, W) float32 normalised boundary-hint signal from boundaries.tif,
        resampled to match the imagery patch size.  None when not available.
    fused:
        (H, W) uint8 fusion of Canny + boundary_hint (0 or 255).
        Equal to canny when boundary_hint is absent.
    contours:
        Extracted Contour objects from the *fused* edge map.
    edge_density:
        Overall edge pixel fraction of the Canny map [0, 1].
    edge_density_fused:
        Edge pixel fraction of the fused map [0, 1].
    blur_kernel:
        Kernel size used for Gaussian blur.
    canny_low:
        Low threshold used for Canny.
    canny_high:
        High threshold used for Canny.
    """

    gray: np.ndarray
    blurred: np.ndarray
    canny: np.ndarray
    gradient_mag: np.ndarray
    gradient_dir: np.ndarray
    boundary_hint: Optional[np.ndarray]
    fused: np.ndarray
    contours: List[Contour]
    edge_density: float
    edge_density_fused: float
    blur_kernel: int
    canny_low: int
    canny_high: int

    # ------------------------------------------------------------------
    # Convenience queries
    # ------------------------------------------------------------------

    @property
    def has_boundary_hint(self) -> bool:
        return self.boundary_hint is not None

    @property
    def n_contours(self) -> int:
        return len(self.contours)

    def largest_contours(self, n: int = 5) -> List[Contour]:
        """Return the *n* largest contours by area."""
        return sorted(self.contours, key=lambda c: c.area_px, reverse=True)[:n]

    def contours_near(
        self,
        cx: float,
        cy: float,
        radius_px: float,
    ) -> List[Contour]:
        """
        Return contours whose centroid falls within *radius_px* of (cx, cy).

        Parameters
        ----------
        cx, cy:
            Reference pixel position.
        radius_px:
            Search radius in pixels.
        """
        result = []
        for c in self.contours:
            ccx, ccy = c.centroid_px
            if (ccx - cx) ** 2 + (ccy - cy) ** 2 <= radius_px ** 2:
                result.append(c)
        return result

    def __repr__(self) -> str:
        return (
            f"EdgeMap(shape={self.gray.shape}  "
            f"canny_density={self.edge_density:.3f}  "
            f"fused_density={self.edge_density_fused:.3f}  "
            f"contours={self.n_contours}  "
            f"hint={'yes' if self.has_boundary_hint else 'no'})"
        )


# ---------------------------------------------------------------------------
# Step 1 – Grayscale conversion
# ---------------------------------------------------------------------------

def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to grayscale.

    Parameters
    ----------
    rgb:
        (H, W, 3) uint8 array in RGB channel order.

    Returns
    -------
    np.ndarray
        (H, W) uint8 grayscale image.
    """
    if rgb.ndim == 2:
        return rgb  # already grayscale
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# ---------------------------------------------------------------------------
# Step 2 – Gaussian blur
# ---------------------------------------------------------------------------

def apply_blur(
    gray: np.ndarray,
    kernel_size: int = 3,
    sigma: float = 0.0,
) -> np.ndarray:
    """
    Apply Gaussian blur to reduce noise before edge detection.

    Parameters
    ----------
    gray:
        (H, W) uint8 grayscale image.
    kernel_size:
        Blur kernel size in pixels (forced to an odd number >= 1).
    sigma:
        Gaussian standard deviation.  0 = auto-derived from kernel_size.

    Returns
    -------
    np.ndarray
        (H, W) uint8 blurred image.
    """
    k = max(1, kernel_size) | 1   # ensure odd, minimum 1
    if k == 1:
        return gray.copy()
    return cv2.GaussianBlur(gray, (k, k), sigmaX=sigma, sigmaY=sigma)


# ---------------------------------------------------------------------------
# Step 3 – Canny edge detection
# ---------------------------------------------------------------------------

def compute_canny(
    blurred: np.ndarray,
    low: int = 30,
    high: int = 80,
    aperture: int = 3,
) -> np.ndarray:
    """
    Apply the Canny edge detector.

    Parameters
    ----------
    blurred:
        (H, W) uint8 pre-blurred grayscale image.
    low:
        Lower hysteresis threshold (weak edges below this are discarded).
    high:
        Upper hysteresis threshold (strong edges above this are kept).
    aperture:
        Sobel aperture size (3, 5, or 7).  Use 3 for fine details.

    Returns
    -------
    np.ndarray
        (H, W) uint8 binary edge map (0 or 255).
    """
    return cv2.Canny(blurred, low, high, apertureSize=aperture)


# ---------------------------------------------------------------------------
# Step 4 – Gradient magnitude and direction
# ---------------------------------------------------------------------------

def compute_gradient(
    gray: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Sobel gradient magnitude and direction.

    Parameters
    ----------
    gray:
        (H, W) uint8 or float32 grayscale image.

    Returns
    -------
    magnitude : np.ndarray
        (H, W) float32 gradient magnitude.
    direction : np.ndarray
        (H, W) float32 gradient direction in radians [-π, π].
    """
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    direction = np.arctan2(gy, gx).astype(np.float32)
    return mag, direction


# ---------------------------------------------------------------------------
# Step 5 – Contour extraction
# ---------------------------------------------------------------------------

def extract_contours(
    edge_map: np.ndarray,
    min_area_px: float = 20.0,
    max_area_px: Optional[float] = None,
    retrieval_mode: int = cv2.RETR_EXTERNAL,
    approx_method: int = cv2.CHAIN_APPROX_SIMPLE,
) -> List[Contour]:
    """
    Find and filter contours in a binary edge map.

    Parameters
    ----------
    edge_map:
        (H, W) uint8 binary image (0 or 255).
    min_area_px:
        Discard contours smaller than this area (noise suppression).
    max_area_px:
        Discard contours larger than this area (remove image-boundary
        artifacts).  None = no upper limit.
    retrieval_mode:
        cv2 contour retrieval mode (default: RETR_EXTERNAL = outer only).
    approx_method:
        cv2 contour approximation method.

    Returns
    -------
    List[Contour]
        Filtered list, sorted by area descending.
    """
    raw, _ = cv2.findContours(edge_map, retrieval_mode, approx_method)
    if raw is None:
        return []

    results: List[Contour] = []
    h, w = edge_map.shape[:2]
    img_area = float(h * w)

    for pts in raw:
        area = cv2.contourArea(pts)
        if area < min_area_px:
            continue
        if max_area_px is not None and area > max_area_px:
            continue

        peri = cv2.arcLength(pts, closed=True)
        x, y, bw, bh = cv2.boundingRect(pts)

        # Closed if contour area is > 1% of its bounding box area
        bbox_area = float(bw * bh) if bw * bh > 0 else 1.0
        is_closed = (area / bbox_area) > 0.01 and peri > 0

        results.append(Contour(
            points=pts,
            area_px=float(area),
            perimeter_px=float(peri),
            bbox_px=(int(x), int(y), int(bw), int(bh)),
            is_closed=is_closed,
        ))

    return sorted(results, key=lambda c: c.area_px, reverse=True)


# ---------------------------------------------------------------------------
# Step 6 – Boundary hint fusion
# ---------------------------------------------------------------------------

def fuse_boundary_hints(
    canny: np.ndarray,
    boundary_hint_raw: np.ndarray,
    hint_threshold: float = 0.3,
    dilation_kernel: int = 3,
    weight_canny: float = 0.7,
    weight_hint: float = 0.3,
) -> np.ndarray:
    """
    Fuse a Canny edge map with a boundary-hint raster.

    The boundary hint (from boundaries.tif) is thresholded, optionally
    dilated, then combined with the Canny map via a weighted OR:

        fused = 255 if (weight_canny × canny_bin + weight_hint × hint_bin) > 0.5

    This means a strong hint can fill gaps where Canny missed an edge,
    while Canny can recover edges where the hint is absent.

    Parameters
    ----------
    canny:
        (H, W) uint8 Canny edge map (0 or 255), from the imagery patch.
    boundary_hint_raw:
        (H, W) float32 or uint8 boundary signal (any scale), aligned to
        the same pixel grid as *canny*.  Will be resampled if sizes differ.
    hint_threshold:
        Normalised threshold [0, 1] above which a hint pixel is treated
        as a boundary candidate.
    dilation_kernel:
        Kernel size for morphological dilation of the hint mask.  Widens
        thin hint lines.  0 = no dilation.
    weight_canny:
        Weight assigned to the Canny signal in the fusion.
    weight_hint:
        Weight assigned to the boundary-hint signal.

    Returns
    -------
    np.ndarray
        (H, W) uint8 fused edge map (0 or 255).
    """
    h, w = canny.shape[:2]

    # Resample hint to match canny size if necessary
    hint = boundary_hint_raw.astype(np.float32)
    if hint.shape != (h, w):
        hint = cv2.resize(hint, (w, h), interpolation=cv2.INTER_LINEAR)

    # Normalise hint to [0, 1]
    hint_min, hint_max = float(hint.min()), float(hint.max())
    if hint_max > hint_min:
        hint = (hint - hint_min) / (hint_max - hint_min)
    else:
        hint = np.zeros_like(hint)

    # Threshold hint
    hint_bin = (hint >= hint_threshold).astype(np.uint8) * 255

    # Optional dilation to widen hint lines
    if dilation_kernel > 1:
        k = max(1, dilation_kernel) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        hint_bin = cv2.dilate(hint_bin, kernel, iterations=1)

    # Weighted fusion: both signals contribute
    canny_f = canny.astype(np.float32) / 255.0
    hint_f  = hint_bin.astype(np.float32) / 255.0
    combined = weight_canny * canny_f + weight_hint * hint_f

    fused = (combined > 0.5).astype(np.uint8) * 255
    logger.debug(
        "Fused edge map: canny_px=%d  hint_px=%d  fused_px=%d",
        int(np.count_nonzero(canny)),
        int(np.count_nonzero(hint_bin)),
        int(np.count_nonzero(fused)),
    )
    return fused


# ---------------------------------------------------------------------------
# Top-level: build a complete EdgeMap
# ---------------------------------------------------------------------------

def build_edge_map(
    rgb: np.ndarray,
    boundary_hint_raw: Optional[np.ndarray] = None,
    blur_kernel: int = 3,
    blur_sigma: float = 0.0,
    canny_low: int = 30,
    canny_high: int = 80,
    canny_aperture: int = 3,
    min_contour_area_px: float = 20.0,
    max_contour_area_px: Optional[float] = None,
    hint_threshold: float = 0.3,
    hint_dilation: int = 3,
    hint_weight: float = 0.3,
) -> EdgeMap:
    """
    Run the full image processing pipeline on one RGB patch and return
    a structured EdgeMap.

    Pipeline:
        rgb  →  grayscale  →  blur  →  Canny  ─┐
                                                 ├─ fuse → contours
        boundary_hint (optional)  ──────────────┘

    Parameters
    ----------
    rgb:
        (H, W, 3) uint8 RGB array.
    boundary_hint_raw:
        (H, W) float32/uint8 boundary hint from boundaries.tif, or None.
    blur_kernel:
        Gaussian blur kernel size (forced odd).
    blur_sigma:
        Gaussian sigma (0 = auto).
    canny_low, canny_high:
        Canny hysteresis thresholds.
    canny_aperture:
        Sobel aperture used inside Canny.
    min_contour_area_px:
        Minimum contour area to keep.
    max_contour_area_px:
        Maximum contour area to keep (None = no limit).
    hint_threshold:
        Normalised boundary-hint threshold for binarisation.
    hint_dilation:
        Dilation kernel for boundary hints.
    hint_weight:
        Relative weight of boundary hint in fusion (0 = ignore hint).

    Returns
    -------
    EdgeMap
    """
    # 1. Grayscale
    gray = to_grayscale(rgb)

    # 2. Blur
    blurred = apply_blur(gray, kernel_size=blur_kernel, sigma=blur_sigma)

    # 3. Canny
    canny = compute_canny(blurred, low=canny_low, high=canny_high,
                          aperture=canny_aperture)

    # 4. Gradient
    grad_mag, grad_dir = compute_gradient(gray)

    # 5. Boundary hint resampling / normalisation (stored separately)
    hint_arr: Optional[np.ndarray] = None
    if boundary_hint_raw is not None:
        h, w = canny.shape
        hint_f = boundary_hint_raw.astype(np.float32)
        if hint_f.shape != (h, w):
            hint_f = cv2.resize(hint_f, (w, h), interpolation=cv2.INTER_LINEAR)
        mn, mx = float(hint_f.min()), float(hint_f.max())
        hint_arr = (hint_f - mn) / (mx - mn + 1e-9)

    # 6. Fusion
    if hint_arr is not None:
        fused = fuse_boundary_hints(
            canny, hint_arr,
            hint_threshold=hint_threshold,
            dilation_kernel=hint_dilation,
            weight_canny=1.0 - hint_weight,
            weight_hint=hint_weight,
        )
    else:
        fused = canny.copy()

    # 7. Contours from fused map
    contours = extract_contours(
        fused,
        min_area_px=min_contour_area_px,
        max_area_px=max_contour_area_px,
    )

    edge_density       = float(np.count_nonzero(canny)) / max(canny.size, 1)
    edge_density_fused = float(np.count_nonzero(fused)) / max(fused.size, 1)

    logger.debug(
        "EdgeMap: shape=%s  canny=%.3f  fused=%.3f  contours=%d  hint=%s",
        gray.shape, edge_density, edge_density_fused, len(contours),
        "yes" if hint_arr is not None else "no",
    )

    return EdgeMap(
        gray=gray,
        blurred=blurred,
        canny=canny,
        gradient_mag=grad_mag,
        gradient_dir=grad_dir,
        boundary_hint=hint_arr,
        fused=fused,
        contours=contours,
        edge_density=edge_density,
        edge_density_fused=edge_density_fused,
        blur_kernel=blur_kernel,
        canny_low=canny_low,
        canny_high=canny_high,
    )


# ---------------------------------------------------------------------------
# Morphological post-processing helpers
# ---------------------------------------------------------------------------

def close_gaps(edge_map: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Apply morphological closing to bridge small gaps in edge lines.

    Parameters
    ----------
    edge_map:
        (H, W) uint8 binary edge map.
    kernel_size:
        Structuring element size (odd, >= 3).

    Returns
    -------
    np.ndarray
        (H, W) uint8 closed edge map.
    """
    k = max(3, kernel_size) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(edge_map, cv2.MORPH_CLOSE, kernel)


def thin_edges(edge_map: np.ndarray) -> np.ndarray:
    """
    Skeletonise (thin) an edge map to single-pixel-wide lines.

    Parameters
    ----------
    edge_map:
        (H, W) uint8 binary edge map.

    Returns
    -------
    np.ndarray
        (H, W) uint8 skeletonised edge map.
    """
    return cv2.ximgproc.thinning(edge_map) if hasattr(cv2, "ximgproc") else edge_map


def adaptive_canny(
    gray: np.ndarray,
    sigma: float = 0.33,
) -> np.ndarray:
    """
    Compute Canny thresholds automatically using the median pixel intensity.

    A common heuristic: low = (1-sigma) × median, high = (1+sigma) × median.
    Works well across varying lighting conditions.

    Parameters
    ----------
    gray:
        (H, W) uint8 grayscale image.
    sigma:
        Controls the spread of thresholds around the median.

    Returns
    -------
    np.ndarray
        (H, W) uint8 Canny edge map.
    """
    v = float(np.median(gray))
    low  = max(0,   int((1.0 - sigma) * v))
    high = min(255, int((1.0 + sigma) * v))
    logger.debug("Adaptive Canny: median=%.1f  low=%d  high=%d", v, low, high)
    return cv2.Canny(gray, low, high)
