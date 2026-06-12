"""
vision.py — Plot patch extraction and visualization utilities.

Phase 3 + 4 responsibilities:
  - Compute buffered bounding box around a polygon in imagery CRS.
  - Extract RGB image patch + affine transform from imagery.tif.
  - Project the plot polygon into patch pixel coordinates.
  - Run the full image-processing pipeline (grayscale → blur → Canny →
    boundary-hint fusion → contours) via image_processing.build_edge_map.
  - Provide visualization helpers for debugging individual patches.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.windows import from_bounds
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shp_transform

from src.image_processing import EdgeMap, build_edge_map

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class PolygonPixelCoords:
    """
    A plot polygon expressed in patch pixel space (col, row).

    Attributes
    ----------
    exterior:
        (N, 2) float32 array of (col, row) coordinates for the outer ring.
    interiors:
        List of (M, 2) arrays for any interior rings (holes). Usually empty.
    bbox_px:
        (col_min, row_min, col_max, row_max) tight bounding box in pixels.
    """

    exterior: np.ndarray          # (N, 2) float32, col=x, row=y
    interiors: List[np.ndarray]   # list of (M, 2) for holes
    bbox_px: Tuple[float, float, float, float]

    @property
    def as_int(self) -> np.ndarray:
        """Exterior as int32 array suitable for cv2.fillPoly / polylines."""
        return self.exterior.astype(np.int32)

    @property
    def centroid_px(self) -> Tuple[float, float]:
        """Centroid in pixel space (col, row)."""
        return float(self.exterior[:, 0].mean()), float(self.exterior[:, 1].mean())


@dataclass
class ImagePatch:
    """
    A satellite image crop centred on one plot.

    Attributes
    ----------
    rgb:
        (H, W, 3) uint8 array in RGB order.
    edges:
        (H, W) uint8 Canny edge map, same spatial extent as rgb.
    gradient:
        (H, W) float32 Sobel gradient magnitude.
    transform:
        Affine transform mapping pixel (col, row) -> imagery CRS (x, y).
    crs:
        Native CRS string of the imagery (e.g. ``"EPSG:3857"``).
    bounds_m:
        (left, bottom, right, top) in the imagery CRS (metres for EPSG:3857).
    pad_m:
        Padding that was applied when extracting this patch.
    edge_density:
        Fraction of edge pixels in the full patch [0, 1].
    poly_px:
        The plot polygon projected into patch pixel coordinates, or None
        if projection failed.
    """

    rgb: np.ndarray
    edges: np.ndarray          # Canny map (H,W) uint8 — kept for back-compat
    gradient: np.ndarray       # Sobel magnitude (H,W) float32
    transform: Affine
    crs: str
    bounds_m: Tuple[float, float, float, float]
    pad_m: float
    edge_density: float
    poly_px: Optional[PolygonPixelCoords] = None
    edge_map: Optional[EdgeMap] = None   # full Phase-4 processing result

    # ------------------------------------------------------------------
    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def shape(self) -> Tuple[int, int]:
        return self.height, self.width

    @property
    def fused_edges(self) -> np.ndarray:
        """Fused edge map (Canny + boundary hint). Falls back to canny."""
        if self.edge_map is not None:
            return self.edge_map.fused
        return self.edges

    def poly_mask(self) -> np.ndarray:
        """
        Return a (H, W) uint8 raster mask from poly_px (255=inside, 0=outside).
        Returns a zero mask when poly_px is None.
        """
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        if self.poly_px is not None:
            pts = self.poly_px.as_int.reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 255)
        return mask

    def edge_density_inside(self) -> float:
        """
        Edge density (fused map) inside the polygon mask only.
        Useful as a per-plot signal quality indicator.
        """
        mask = self.poly_mask()
        inside = self.fused_edges[mask == 255]
        if inside.size == 0:
            return 0.0
        return float(np.count_nonzero(inside)) / inside.size


@dataclass
class BoundaryPatch:
    """
    Crop from the pre-computed boundary-hint raster (boundaries.tif).

    Attributes
    ----------
    data:
        (H, W) float32 boundary probability / intensity.
    transform:
        Affine transform for the crop.
    crs:
        CRS string of the boundary raster.
    bounds_m:
        (left, bottom, right, top) in the boundary raster CRS.
    """

    data: np.ndarray
    transform: Affine
    crs: str
    bounds_m: Tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# CRS helpers
# ---------------------------------------------------------------------------

def _tf_lonlat_to(crs_to: str) -> Transformer:
    return Transformer.from_crs("EPSG:4326", crs_to, always_xy=True)


def _tf_to_lonlat(crs_from: str) -> Transformer:
    return Transformer.from_crs(crs_from, "EPSG:4326", always_xy=True)


def geom_to_crs(geom_4326: BaseGeometry, target_crs: str) -> BaseGeometry:
    """Reproject a EPSG:4326 geometry to *target_crs*."""
    tf = _tf_lonlat_to(target_crs)
    return shp_transform(lambda xs, ys, zs=None: tf.transform(xs, ys), geom_4326)


def lonlat_to_pixel(
    src: rasterio.DatasetReader, lon: float, lat: float
) -> Tuple[int, int]:
    """Convert (lon, lat) -> (col, row) pixel in *src*."""
    tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    x, y = tf.transform(lon, lat)
    row, col = src.index(x, y)
    return int(col), int(row)


def pixel_to_lonlat(
    src: rasterio.DatasetReader, col: float, row: float
) -> Tuple[float, float]:
    """Convert (col, row) pixel -> (lon, lat)."""
    x, y = src.xy(row, col)
    tf = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
    lon, lat = tf.transform(x, y)
    return float(lon), float(lat)


# ---------------------------------------------------------------------------
# Buffered bounding box
# ---------------------------------------------------------------------------

def buffered_bbox(
    geom_4326: BaseGeometry,
    src: rasterio.DatasetReader,
    pad_m: float,
) -> Tuple[float, float, float, float]:
    """
    Compute a buffered axis-aligned bounding box for *geom_4326* in the
    imagery CRS, clipped to the dataset extent.

    Parameters
    ----------
    geom_4326:
        Plot geometry in EPSG:4326.
    src:
        Open rasterio dataset (defines CRS and spatial extent).
    pad_m:
        Padding in metres added to each side of the geometry bbox.

    Returns
    -------
    (left, bottom, right, top) in imagery CRS metres, or raises ValueError
    when the geometry doesn't overlap the imagery extent.
    """
    g = geom_to_crs(geom_4326, str(src.crs))
    minx, miny, maxx, maxy = g.bounds
    left   = minx - pad_m
    bottom = miny - pad_m
    right  = maxx + pad_m
    top    = maxy + pad_m

    dl, db, dr, dt = src.bounds
    left, bottom = max(left, dl), max(bottom, db)
    right, top   = min(right, dr), min(top, dt)

    if right <= left or top <= bottom:
        raise ValueError(
            f"Plot bbox (pad={pad_m}m) does not overlap imagery extent. "
            f"Plot bounds: {g.bounds}  Imagery: {src.bounds}"
        )
    return left, bottom, right, top


# ---------------------------------------------------------------------------
# Polygon → patch pixel projection
# ---------------------------------------------------------------------------

def project_polygon_to_patch(
    geom_4326: BaseGeometry,
    patch_transform: Affine,
    imagery_crs: str,
) -> Optional[PolygonPixelCoords]:
    """
    Project a EPSG:4326 polygon into the pixel coordinate system of a patch.

    Uses the inverse of *patch_transform* to convert imagery-CRS coordinates
    to (col, row) pixel positions.

    Parameters
    ----------
    geom_4326:
        Plot geometry in EPSG:4326.
    patch_transform:
        Affine transform from ``src.window_transform(window)``; maps
        (col, row) -> (x_crs, y_crs).
    imagery_crs:
        CRS string of the imagery (e.g. ``"EPSG:3857"``).

    Returns
    -------
    PolygonPixelCoords or None if the geometry is empty / invalid.
    """
    try:
        geom_img = geom_to_crs(geom_4326, imagery_crs)
        inv_tf = ~patch_transform   # (x_crs, y_crs) -> (col, row)

        def _ring_to_px(coords: np.ndarray) -> np.ndarray:
            """Apply inverse affine to an (N, 2) array of CRS coords."""
            cols = inv_tf.a * coords[:, 0] + inv_tf.b * coords[:, 1] + inv_tf.c
            rows = inv_tf.d * coords[:, 0] + inv_tf.e * coords[:, 1] + inv_tf.f
            return np.column_stack([cols, rows]).astype(np.float32)

        polys = (
            [geom_img] if geom_img.geom_type == "Polygon"
            else list(geom_img.geoms)
        )

        # Merge all sub-polygon exteriors; take the largest one as primary
        all_ext: List[np.ndarray] = []
        all_int: List[np.ndarray] = []
        for poly in polys:
            ext_coords = np.array(poly.exterior.coords)
            all_ext.append(_ring_to_px(ext_coords))
            for interior in poly.interiors:
                all_int.append(_ring_to_px(np.array(interior.coords)))

        if not all_ext:
            return None

        # Use the largest exterior ring as the representative one
        primary = max(all_ext, key=lambda a: len(a))
        all_cols = np.concatenate([e[:, 0] for e in all_ext])
        all_rows = np.concatenate([e[:, 1] for e in all_ext])

        return PolygonPixelCoords(
            exterior=primary,
            interiors=all_int,
            bbox_px=(
                float(all_cols.min()), float(all_rows.min()),
                float(all_cols.max()), float(all_rows.max()),
            ),
        )
    except Exception as exc:
        logger.debug("Polygon projection failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Main patch extractor
# ---------------------------------------------------------------------------

def extract_patch(
    imagery_path: Path,
    geom_4326: BaseGeometry,
    pad_m: float = 30.0,
    canny_low: int = 30,
    canny_high: int = 80,
    blur_kernel: int = 3,
    boundary_hint_raw: Optional[np.ndarray] = None,
    hint_weight: float = 0.3,
) -> Optional[ImagePatch]:
    """
    Extract a satellite image patch around *geom_4326* and run the full
    image-processing pipeline (Phase 3 + 4).

    Steps:
      1. Compute a buffered bounding box.
      2. Read RGB bands from the rasterio window.
      3. Project the polygon into patch pixel coordinates.
      4. Run ``build_edge_map`` (grayscale → blur → Canny → gradient →
         optional boundary-hint fusion → contours).
      5. Return a fully populated ``ImagePatch`` with an attached ``EdgeMap``.

    Parameters
    ----------
    imagery_path:
        Path to the GeoTIFF satellite mosaic.
    geom_4326:
        Plot polygon in EPSG:4326.
    pad_m:
        Padding in metres around the geometry bbox.
    canny_low, canny_high:
        Canny detector thresholds.
    blur_kernel:
        Gaussian blur kernel size (forced odd).
    boundary_hint_raw:
        Optional (H', W') float32 boundary-hint raster crop to fuse with
        Canny edges.  Resampled to match the imagery patch size automatically.
    hint_weight:
        Weight [0, 1] given to the boundary hint during fusion.

    Returns
    -------
    ImagePatch or None on failure.
    """
    try:
        with rasterio.open(imagery_path) as src:
            # 1. Buffered bbox
            left, bottom, right, top = buffered_bbox(geom_4326, src, pad_m)

            # 2. Read RGB
            window = from_bounds(left, bottom, right, top, transform=src.transform)
            if window.width < 1 or window.height < 1:
                return None

            raw = src.read([1, 2, 3], window=window)   # (3, H, W)
            rgb = np.transpose(raw, (1, 2, 0)).astype(np.uint8)
            patch_tf = src.window_transform(window)
            crs_str  = str(src.crs)

        # 3. Project polygon -> pixel coords
        poly_px = project_polygon_to_patch(geom_4326, patch_tf, crs_str)

        # 4. Full image-processing pipeline (Phase 4)
        em = build_edge_map(
            rgb=rgb,
            boundary_hint_raw=boundary_hint_raw,
            blur_kernel=blur_kernel,
            canny_low=canny_low,
            canny_high=canny_high,
            hint_weight=hint_weight,
        )

        return ImagePatch(
            rgb=rgb,
            edges=em.canny,          # backward-compat: raw Canny
            gradient=em.gradient_mag,
            transform=patch_tf,
            crs=crs_str,
            bounds_m=(left, bottom, right, top),
            pad_m=pad_m,
            edge_density=em.edge_density,
            poly_px=poly_px,
            edge_map=em,             # full Phase-4 result
        )

    except Exception as exc:
        logger.warning("extract_patch failed: %s", exc)
        return None




def extract_boundary_patch(
    boundaries_path: Path,
    geom_4326: BaseGeometry,
    pad_m: float = 30.0,
) -> Optional[BoundaryPatch]:
    """
    Crop the boundary-hint raster around *geom_4326*.

    Parameters
    ----------
    boundaries_path:
        Path to boundaries.tif.
    geom_4326:
        Plot polygon in EPSG:4326.
    pad_m:
        Padding in metres.

    Returns
    -------
    BoundaryPatch or None on failure.
    """
    try:
        with rasterio.open(boundaries_path) as src:
            left, bottom, right, top = buffered_bbox(geom_4326, src, pad_m)
            window = from_bounds(left, bottom, right, top, transform=src.transform)
            data   = src.read(1, window=window).astype(np.float32)
            tf     = src.window_transform(window)
            crs    = str(src.crs)

        return BoundaryPatch(
            data=data,
            transform=tf,
            crs=crs,
            bounds_m=(left, bottom, right, top),
        )
    except Exception as exc:
        logger.warning("extract_boundary_patch failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Visualization utilities
# ---------------------------------------------------------------------------

def visualize_patch(
    patch: ImagePatch,
    title: str = "Plot Patch",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """
    Render a 4-panel debug figure for one ImagePatch.

    Panels:
      1. RGB satellite image with polygon overlay (red outline).
      2. Canny edge map with polygon overlay.
      3. Sobel gradient magnitude (heat-map).
      4. Inside-polygon mask.

    Parameters
    ----------
    patch:
        The ImagePatch to visualise.
    title:
        Figure super-title.
    save_path:
        If provided, save the figure to this path (PNG).
    show:
        Whether to call ``plt.show()``.
    """
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # ---- Panel 1: RGB + polygon outline ----------------------------------
    ax = axes[0]
    ax.imshow(patch.rgb)
    ax.set_title(f"RGB  ({patch.width}x{patch.height}px)")
    ax.axis("off")
    _draw_polygon_on_axes(ax, patch.poly_px, color="red", linewidth=1.5)

    # ---- Panel 2: Edges + polygon ----------------------------------------
    ax = axes[1]
    ax.imshow(patch.edges, cmap="gray")
    ax.set_title(f"Canny edges  (density={patch.edge_density:.3f})")
    ax.axis("off")
    _draw_polygon_on_axes(ax, patch.poly_px, color="lime", linewidth=1.5)

    # ---- Panel 3: Gradient magnitude -------------------------------------
    ax = axes[2]
    grad_norm = patch.gradient / (patch.gradient.max() + 1e-6)
    ax.imshow(grad_norm, cmap="inferno")
    ax.set_title("Sobel gradient magnitude")
    ax.axis("off")
    _draw_polygon_on_axes(ax, patch.poly_px, color="cyan", linewidth=1.5)

    # ---- Panel 4: Inside-polygon mask ------------------------------------
    ax = axes[3]
    mask = patch.poly_mask()
    ax.imshow(mask, cmap="gray")
    inside_density = patch.edge_density_inside()
    ax.set_title(f"Polygon mask  (edge inside={inside_density:.3f})")
    ax.axis("off")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(str(save_path), dpi=120, bbox_inches="tight")
        logger.info("Saved patch visualisation: %s", save_path)

    if show:
        plt.show()
    else:
        plt.close(fig)


def visualize_patch_comparison(
    patch: ImagePatch,
    corrected_poly_4326: Optional[BaseGeometry],
    original_poly_4326: BaseGeometry,
    title: str = "Original vs Corrected",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> None:
    """
    Side-by-side comparison of original and corrected polygon on the RGB patch.

    Parameters
    ----------
    patch:
        The ImagePatch (extracted around the original polygon).
    corrected_poly_4326:
        Corrected polygon in EPSG:4326. If None, only the original is shown.
    original_poly_4326:
        Original official polygon in EPSG:4326.
    title:
        Figure title.
    save_path:
        Optional save path.
    show:
        Whether to display the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    orig_px = project_polygon_to_patch(
        original_poly_4326, patch.transform, patch.crs
    )
    corr_px = (
        project_polygon_to_patch(corrected_poly_4326, patch.transform, patch.crs)
        if corrected_poly_4326 is not None
        else None
    )

    for ax, poly_px, label, color in [
        (axes[0], orig_px, "Original (official)", "red"),
        (axes[1], corr_px or orig_px, "Corrected" if corr_px else "Original (no correction)", "lime"),
    ]:
        ax.imshow(patch.rgb)
        ax.set_title(label, fontsize=11)
        ax.axis("off")
        _draw_polygon_on_axes(ax, poly_px, color=color, linewidth=2.0)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(str(save_path), dpi=120, bbox_inches="tight")
        logger.info("Saved comparison: %s", save_path)

    if show:
        plt.show()
    else:
        plt.close(fig)


def save_patch_png(patch: ImagePatch, path: Path) -> None:
    """
    Save the raw RGB patch as a PNG file (no axes, no decoration).

    Parameters
    ----------
    patch:
        The ImagePatch to save.
    path:
        Destination .png file path.
    """
    from PIL import Image
    Image.fromarray(patch.rgb).save(str(path))
    logger.debug("Saved patch PNG: %s", path)


# ---------------------------------------------------------------------------
# Internal drawing helper
# ---------------------------------------------------------------------------

def _draw_polygon_on_axes(
    ax: plt.Axes,
    poly_px: Optional[PolygonPixelCoords],
    color: str = "red",
    linewidth: float = 1.5,
) -> None:
    """Draw polygon exterior (and interiors) on a matplotlib Axes."""
    if poly_px is None:
        return
    ext = poly_px.exterior
    ax.plot(
        np.append(ext[:, 0], ext[0, 0]),
        np.append(ext[:, 1], ext[0, 1]),
        color=color, linewidth=linewidth,
    )
    for interior in poly_px.interiors:
        ax.plot(
            np.append(interior[:, 0], interior[0, 0]),
            np.append(interior[:, 1], interior[0, 1]),
            color=color, linewidth=linewidth, linestyle="--",
        )


# ---------------------------------------------------------------------------
# Signal utilities
# ---------------------------------------------------------------------------

def compute_gradient_magnitude(rgb: np.ndarray) -> np.ndarray:
    """
    Return a float32 Sobel gradient-magnitude map for an RGB image.

    Parameters
    ----------
    rgb:
        (H, W, 3) uint8 array.

    Returns
    -------
    np.ndarray
        (H, W) float32 gradient magnitude.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)
