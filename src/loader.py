"""
loader.py — Village data loading, validation, and diagnostics.

Responsibilities:
  - Load input.geojson (plots), imagery.tif, boundaries.tif (optional),
    and example_truths.geojson (optional) from a village bundle directory.
  - Validate CRS consistency across all raster and vector layers.
  - Report geometry validity, plot counts, bounds, and available columns.
  - Expose a rich VillageData dataclass with helper methods for downstream
    modules (plot geometry access, raster metadata, bounding boxes, etc.).

Design principle
----------------
This module is the only place that touches the filesystem.  Everything
downstream receives a VillageData and never reopens files directly —
except rasterio datasets, which are opened via the path stored here.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.crs import CRS as RasterioCRS
from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# sys.path helper (starter-kit injection)
# ---------------------------------------------------------------------------

def _ensure_bhume_on_path(starter_kit_root: Path) -> None:
    """Add the starter-kit root to sys.path so ``bhume`` can be imported."""
    kit = str(Path(starter_kit_root).resolve())
    if kit not in sys.path:
        sys.path.insert(0, kit)
        logger.debug("Added starter-kit to sys.path: %s", kit)


# ---------------------------------------------------------------------------
# Raster metadata container
# ---------------------------------------------------------------------------

@dataclass
class RasterMeta:
    """
    Lightweight snapshot of a GeoTIFF's metadata.

    Attributes
    ----------
    path:
        Absolute path to the raster file.
    width, height:
        Pixel dimensions.
    band_count:
        Number of bands.
    crs:
        Native CRS as a pyproj CRS object.
    crs_epsg:
        EPSG code of the native CRS (None if non-standard).
    bounds_native:
        (left, bottom, right, top) in the raster's native CRS.
    bounds_4326:
        (west, south, east, north) in EPSG:4326 lon/lat.
    resolution_m:
        Approximate ground sampling distance in metres (x-axis).
    dtype:
        NumPy dtype of band 1.
    nodata:
        Nodata value or None.
    file_size_mb:
        File size in megabytes.
    """

    path: Path
    width: int
    height: int
    band_count: int
    crs: CRS
    crs_epsg: Optional[int]
    bounds_native: Tuple[float, float, float, float]
    bounds_4326: Tuple[float, float, float, float]
    resolution_m: float
    dtype: str
    nodata: Optional[float]
    file_size_mb: float

    def __str__(self) -> str:
        epsg = f"EPSG:{self.crs_epsg}" if self.crs_epsg else str(self.crs)
        return (
            f"{self.path.name}: {self.width}x{self.height}px  "
            f"{self.band_count}B  {epsg}  ~{self.resolution_m:.2f}m/px  "
            f"{self.file_size_mb:.1f}MB"
        )


def _read_raster_meta(path: Path) -> RasterMeta:
    """Open *path* briefly and capture all relevant metadata."""
    with rasterio.open(path) as src:
        rio_crs: RasterioCRS = src.crs
        pyproj_crs = CRS.from_user_input(rio_crs.to_wkt())
        epsg = rio_crs.to_epsg()

        # Convert bounds to EPSG:4326
        left, bottom, right, top = src.bounds
        if epsg != 4326:
            tf = Transformer.from_crs(pyproj_crs, CRS.from_epsg(4326), always_xy=True)
            w, s = tf.transform(left, bottom)
            e, n = tf.transform(right, top)
            bounds_4326 = (w, s, e, n)
        else:
            bounds_4326 = (left, bottom, right, top)

        # Approximate resolution in metres
        transform = src.transform
        if epsg == 4326:
            # 1 degree ≈ 111_320 m at equator
            res_m = abs(transform.a) * 111_320
        else:
            res_m = abs(transform.a)

        return RasterMeta(
            path=path,
            width=src.width,
            height=src.height,
            band_count=src.count,
            crs=pyproj_crs,
            crs_epsg=epsg,
            bounds_native=(left, bottom, right, top),
            bounds_4326=bounds_4326,
            resolution_m=res_m,
            dtype=str(src.dtypes[0]),
            nodata=src.nodata,
            file_size_mb=path.stat().st_size / 1024 / 1024,
        )


# ---------------------------------------------------------------------------
# Geometry validity report
# ---------------------------------------------------------------------------

@dataclass
class GeometryReport:
    """
    Summary of geometry validity for a GeoDataFrame.

    Attributes
    ----------
    total:
        Total number of features.
    valid:
        Count of geometries that pass ``is_valid``.
    invalid:
        Count of invalid geometries.
    null:
        Count of null / empty geometries.
    geom_types:
        Distinct geometry type strings present.
    invalid_plot_numbers:
        List of plot_number values with invalid geometry (up to 20).
    """

    total: int
    valid: int
    invalid: int
    null: int
    geom_types: List[str]
    invalid_plot_numbers: List[str] = field(default_factory=list)

    @property
    def all_valid(self) -> bool:
        return self.invalid == 0 and self.null == 0

    def __str__(self) -> str:
        status = "OK all valid" if self.all_valid else f"WARN {self.invalid} invalid, {self.null} null"
        types = ", ".join(self.geom_types) or "none"
        s = f"{self.total} features  ({status})  types=[{types}]"
        if self.invalid_plot_numbers:
            sample = self.invalid_plot_numbers[:5]
            s += f"\n      invalid plots (sample): {sample}"
        return s


def _check_geometry(gdf: gpd.GeoDataFrame) -> GeometryReport:
    """Compute a GeometryReport for *gdf*."""
    null_mask = gdf.geometry.isna() | gdf.geometry.is_empty
    n_null = int(null_mask.sum())
    non_null = gdf[~null_mask]
    valid_mask = non_null.geometry.is_valid
    n_valid = int(valid_mask.sum())
    n_invalid = len(non_null) - n_valid

    invalid_pns: List[str] = []
    if n_invalid > 0 and "plot_number" in gdf.columns:
        invalid_pns = (
            non_null[~valid_mask]["plot_number"].astype(str).tolist()[:20]
        )

    geom_types = sorted(gdf.geometry.geom_type.dropna().unique().tolist())
    return GeometryReport(
        total=len(gdf),
        valid=n_valid,
        invalid=n_invalid,
        null=n_null,
        geom_types=geom_types,
        invalid_plot_numbers=invalid_pns,
    )


# ---------------------------------------------------------------------------
# CRS validation
# ---------------------------------------------------------------------------

@dataclass
class CRSReport:
    """
    Cross-layer CRS compatibility summary.

    Attributes
    ----------
    plots_epsg:
        EPSG of the plots GeoDataFrame after normalisation.
    imagery_epsg:
        EPSG of imagery.tif.
    boundaries_epsg:
        EPSG of boundaries.tif (None if absent).
    imagery_consistent:
        True when imagery and plots can be spatially related (both known CRS).
    boundaries_consistent:
        True when boundaries CRS matches imagery (or boundaries absent).
    warnings:
        Human-readable warnings.
    """

    plots_epsg: int
    imagery_epsg: Optional[int]
    boundaries_epsg: Optional[int]
    imagery_consistent: bool
    boundaries_consistent: bool
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.imagery_consistent and self.boundaries_consistent

    def __str__(self) -> str:
        lines = [
            f"  plots       : EPSG:{self.plots_epsg}",
            f"  imagery     : EPSG:{self.imagery_epsg}",
        ]
        if self.boundaries_epsg is not None:
            lines.append(f"  boundaries  : EPSG:{self.boundaries_epsg}")
        else:
            lines.append("  boundaries  : absent")
        status = "OK consistent" if self.ok else "WARN inconsistencies found"
        lines.append(f"  status      : {status}")
        for w in self.warnings:
            lines.append(f"  [!] {w}")
        return "\n".join(lines)


def _validate_crs(
    plots: gpd.GeoDataFrame,
    imagery_meta: RasterMeta,
    boundaries_meta: Optional[RasterMeta],
) -> CRSReport:
    """Cross-check CRS values across all layers."""
    warnings: List[str] = []
    plots_epsg = plots.crs.to_epsg() if plots.crs else None

    # Plots must be EPSG:4326 after normalisation
    if plots_epsg != 4326:
        warnings.append(
            f"Plots CRS is EPSG:{plots_epsg} — expected 4326 after normalisation."
        )

    # Imagery must have a known CRS
    imagery_consistent = imagery_meta.crs_epsg is not None
    if not imagery_consistent:
        warnings.append("imagery.tif has no recognised EPSG code.")

    # Boundaries must match imagery CRS (if present)
    bnd_epsg = boundaries_meta.crs_epsg if boundaries_meta else None
    bnd_consistent = True
    if boundaries_meta is not None:
        if bnd_epsg != imagery_meta.crs_epsg:
            bnd_consistent = False
            warnings.append(
                f"boundaries.tif CRS (EPSG:{bnd_epsg}) differs from "
                f"imagery.tif CRS (EPSG:{imagery_meta.crs_epsg})."
            )

    # Check spatial overlap between plots and imagery
    if imagery_meta.crs_epsg and plots_epsg == 4326:
        pw, ps, pe, pn = plots.total_bounds  # lon/lat
        iw, is_, ie, inn = imagery_meta.bounds_4326
        overlap = pw < ie and pe > iw and ps < inn and pn > is_
        if not overlap:
            warnings.append(
                "Plots bounding box does not overlap imagery bounding box in EPSG:4326. "
                "Check that the village bundle matches the imagery file."
            )

    return CRSReport(
        plots_epsg=plots_epsg or -1,
        imagery_epsg=imagery_meta.crs_epsg,
        boundaries_epsg=bnd_epsg,
        imagery_consistent=imagery_consistent,
        boundaries_consistent=bnd_consistent,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Column / attribute report
# ---------------------------------------------------------------------------

@dataclass
class ColumnReport:
    """Summary of columns present in the plots GeoDataFrame."""

    columns: List[str]
    expected: List[str]
    missing: List[str]
    extra: List[str]
    null_counts: Dict[str, int]

    def __str__(self) -> str:
        lines = [f"  columns ({len(self.columns)}): {', '.join(self.columns)}"]
        if self.missing:
            lines.append(f"  [!] missing expected: {self.missing}")
        if self.extra:
            lines.append(f"  extra (ok): {self.extra}")
        nulls = {k: v for k, v in self.null_counts.items() if v > 0}
        if nulls:
            lines.append(f"  null counts: {nulls}")
        return "\n".join(lines)


_EXPECTED_COLUMNS = [
    "plot_number", "village", "map_area_sqm",
    "recorded_area_sqm", "recorded_area_ha", "pot_kharaba_ha", "surveys",
]


def _check_columns(gdf: gpd.GeoDataFrame) -> ColumnReport:
    cols = [c for c in gdf.columns if c != "geometry"]
    missing = [c for c in _EXPECTED_COLUMNS if c not in cols]
    extra = [c for c in cols if c not in _EXPECTED_COLUMNS]
    null_counts = {
        c: int(gdf[c].isna().sum())
        for c in cols
        if c in gdf.columns
    }
    return ColumnReport(
        columns=cols,
        expected=_EXPECTED_COLUMNS,
        missing=missing,
        extra=extra,
        null_counts=null_counts,
    )


# ---------------------------------------------------------------------------
# Main VillageData dataclass
# ---------------------------------------------------------------------------

@dataclass
class VillageData:
    """
    All data for one village bundle, loaded, validated, and indexed.

    Attributes
    ----------
    slug:
        Village directory name used as a unique identifier.
    village_dir:
        Absolute path to the village bundle directory.
    plots:
        GeoDataFrame in EPSG:4326, indexed by ``plot_number`` (string).
    imagery_path:
        Path to the GeoTIFF satellite mosaic.
    imagery_meta:
        Lightweight metadata snapshot for imagery.tif.
    boundaries_path:
        Path to boundaries.tif, or None if absent.
    boundaries_meta:
        Metadata snapshot for boundaries.tif, or None.
    example_truths:
        GeoDataFrame of hand-aligned true boundaries, or None.
    geom_report:
        Geometry validity summary for the plots layer.
    crs_report:
        Cross-layer CRS consistency report.
    col_report:
        Column presence / null-count report.
    """

    slug: str
    village_dir: Path
    plots: gpd.GeoDataFrame
    imagery_path: Path
    imagery_meta: RasterMeta
    boundaries_path: Optional[Path]
    boundaries_meta: Optional[RasterMeta]
    example_truths: Optional[gpd.GeoDataFrame]
    geom_report: GeometryReport
    crs_report: CRSReport
    col_report: ColumnReport

    # ------------------------------------------------------------------
    # Basic properties
    # ------------------------------------------------------------------

    @property
    def n_plots(self) -> int:
        """Total number of plots."""
        return len(self.plots)

    @property
    def has_boundaries(self) -> bool:
        """True when boundaries.tif is available."""
        return self.boundaries_path is not None

    @property
    def has_truths(self) -> bool:
        """True when example_truths.geojson is available."""
        return self.example_truths is not None

    @property
    def n_truths(self) -> int:
        """Number of example truth plots (0 if absent)."""
        return 0 if self.example_truths is None else len(self.example_truths)

    # ------------------------------------------------------------------
    # Plot access helpers
    # ------------------------------------------------------------------

    def get_plot_geom(self, plot_number: str) -> BaseGeometry:
        """
        Return the official Shapely geometry for one plot.

        Parameters
        ----------
        plot_number:
            Plot identifier (string).

        Raises
        ------
        KeyError
            If the plot_number is not found.
        """
        return self.plots.loc[str(plot_number), "geometry"]

    def get_plot_props(self, plot_number: str) -> Dict[str, Any]:
        """
        Return a dict of scalar properties for one plot (no geometry column).

        Parameters
        ----------
        plot_number:
            Plot identifier (string).
        """
        row = self.plots.loc[str(plot_number)]
        return {k: v for k, v in row.items() if k != "geometry"}

    def plots_in_bounds(
        self,
        west: float,
        south: float,
        east: float,
        north: float,
    ) -> gpd.GeoDataFrame:
        """
        Return a sub-GeoDataFrame of plots whose centroids fall inside a
        lon/lat bounding box.

        Parameters
        ----------
        west, south, east, north:
            Bounding box in EPSG:4326 decimal degrees.
        """
        cx = self.plots.geometry.centroid.x
        cy = self.plots.geometry.centroid.y
        mask = (cx >= west) & (cx <= east) & (cy >= south) & (cy <= north)
        return self.plots[mask]

    def get_truth_geom(self, plot_number: str) -> Optional[BaseGeometry]:
        """
        Return the example-truth geometry for *plot_number*, or None.

        Parameters
        ----------
        plot_number:
            Plot identifier (string).
        """
        if self.example_truths is None:
            return None
        pn = str(plot_number)
        if pn not in self.example_truths.index:
            return None
        return self.example_truths.loc[pn, "geometry"]

    # ------------------------------------------------------------------
    # Raster metadata helpers
    # ------------------------------------------------------------------

    def imagery_bounds_4326(self) -> Tuple[float, float, float, float]:
        """Return (west, south, east, north) of imagery in EPSG:4326."""
        return self.imagery_meta.bounds_4326

    def plots_bounds_4326(self) -> Tuple[float, float, float, float]:
        """Return (west, south, east, north) of all plots in EPSG:4326."""
        return tuple(self.plots.total_bounds)  # type: ignore[return-value]

    def imagery_resolution_m(self) -> float:
        """Approximate ground resolution of the imagery in metres per pixel."""
        return self.imagery_meta.resolution_m

    # ------------------------------------------------------------------
    # Area helpers
    # ------------------------------------------------------------------

    def area_ratio(self, plot_number: str) -> Optional[float]:
        """
        Ratio of drawn map area to total recorded area (cultivable + pot-kharaba).

        Returns None when recorded area is unavailable or zero.
        """
        props = self.get_plot_props(plot_number)
        map_area = props.get("map_area_sqm")
        rec_area = props.get("recorded_area_sqm")
        pot_ha = props.get("pot_kharaba_ha") or 0.0
        if map_area is None or rec_area is None:
            return None
        total = rec_area + pot_ha * 10_000
        if total <= 0:
            return None
        return float(map_area / total)

    # ------------------------------------------------------------------
    # Repr / diagnostics
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"VillageData(slug={self.slug!r}, plots={self.n_plots}, "
            f"truths={self.n_truths}, boundaries={'yes' if self.has_boundaries else 'no'})"
        )

    def describe(self) -> str:
        """
        Return a multi-line diagnostic string summarising the full bundle.

        Suitable for printing at startup or logging at INFO level.
        """
        sep = "=" * 64
        lines = [
            sep,
            f"Village Bundle: {self.slug}",
            f"Directory     : {self.village_dir}",
            sep,
            "",
            "-- Plots (input.geojson) " + "-" * 39,
            f"  Total plots : {self.n_plots}",
            f"  Geometry    : {self.geom_report}",
            f"  Bounds (deg): W={self.plots.total_bounds[0]:.6f}  "
            f"S={self.plots.total_bounds[1]:.6f}  "
            f"E={self.plots.total_bounds[2]:.6f}  "
            f"N={self.plots.total_bounds[3]:.6f}",
            "",
            "-- Columns " + "-" * 52,
            str(self.col_report),
            "",
            "-- Imagery (imagery.tif) " + "-" * 38,
            f"  {self.imagery_meta}",
            f"  Bounds (deg): W={self.imagery_meta.bounds_4326[0]:.6f}  "
            f"S={self.imagery_meta.bounds_4326[1]:.6f}  "
            f"E={self.imagery_meta.bounds_4326[2]:.6f}  "
            f"N={self.imagery_meta.bounds_4326[3]:.6f}",
            "",
        ]
        if self.has_boundaries:
            lines += [
                "-- Boundaries (boundaries.tif) " + "-" * 32,
                f"  {self.boundaries_meta}",
                "",
            ]
        else:
            lines += ["-- Boundaries : absent " + "-" * 41, ""]

        lines += [
            "-- CRS Consistency " + "-" * 44,
            str(self.crs_report),
            "",
        ]
        if self.has_truths:
            lines += [
                "-- Example Truths " + "-" * 45,
                f"  {self.n_truths} hand-aligned truth(s): "
                f"plot_numbers = {list(self.example_truths.index)}",
                "",
            ]
        else:
            lines += ["-- Example Truths : absent " + "-" * 37, ""]

        # Area-ratio quick stats
        ratios = [
            self.area_ratio(pn)
            for pn in self.plots.index
        ]
        valid_ratios = [r for r in ratios if r is not None and not np.isnan(r)]
        if valid_ratios:
            arr = np.array(valid_ratios)
            lines += [
                "-- Area Consistency (map_area / recorded_area) " + "-" * 17,
                f"  n with recorded area : {len(valid_ratios)} / {self.n_plots}",
                f"  min   : {arr.min():.3f}",
                f"  p25   : {float(np.percentile(arr, 25)):.3f}",
                f"  median: {float(np.median(arr)):.3f}",
                f"  p75   : {float(np.percentile(arr, 75)):.3f}",
                f"  max   : {arr.max():.3f}",
                f"  ratio < 0.5 (suspect small): {int((arr < 0.5).sum())}",
                f"  ratio > 2.0 (suspect large): {int((arr > 2.0).sum())}",
                "",
            ]

        lines.append(sep)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_village(
    village_dir: str | Path,
    starter_kit_root: Optional[Path] = None,
    print_report: bool = False,
) -> VillageData:
    """
    Load and validate a complete village bundle from *village_dir*.

    Parameters
    ----------
    village_dir:
        Directory containing ``input.geojson`` and ``imagery.tif``.
        ``boundaries.tif`` and ``example_truths.geojson`` are loaded if found.
    starter_kit_root:
        If provided, adds the bhume starter-kit to sys.path.
    print_report:
        When True, call ``print(village.describe())`` before returning.

    Returns
    -------
    VillageData

    Raises
    ------
    FileNotFoundError
        If required files are missing.
    ValueError
        If the GeoJSON lacks a ``plot_number`` column, or CRS is unknown and
        cannot be assumed.
    """
    d = Path(village_dir).resolve()
    logger.info("Loading village bundle: %s", d)

    if starter_kit_root is not None:
        _ensure_bhume_on_path(starter_kit_root)

    # ── Required files ────────────────────────────────────────────────
    input_path  = d / "input.geojson"
    imagery_path = d / "imagery.tif"

    for p in (input_path, imagery_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p.name} not found in {d}. "
                "Ensure the village bundle directory is correct."
            )

    # ── Plots ─────────────────────────────────────────────────────────
    logger.debug("Reading input.geojson …")
    plots = gpd.read_file(input_path)

    if "plot_number" not in plots.columns:
        raise ValueError(
            "input.geojson missing 'plot_number' column — check the bundle."
        )

    plots["plot_number"] = plots["plot_number"].astype(str)
    plots = plots.set_index("plot_number", drop=False)

    if plots.crs is None:
        plots = plots.set_crs("EPSG:4326")
        logger.warning("input.geojson had no CRS — assumed EPSG:4326.")
    elif plots.crs.to_epsg() != 4326:
        logger.info("Reprojecting plots %s → EPSG:4326", plots.crs)
        plots = plots.to_crs("EPSG:4326")

    logger.info("  %d plots loaded.", len(plots))

    # ── Raster metadata ───────────────────────────────────────────────
    logger.debug("Reading imagery metadata …")
    imagery_meta = _read_raster_meta(imagery_path)
    logger.info("  imagery: %s", imagery_meta)

    boundaries_path: Optional[Path] = None
    boundaries_meta: Optional[RasterMeta] = None
    bnd_path = d / "boundaries.tif"
    if bnd_path.exists():
        boundaries_path = bnd_path
        boundaries_meta = _read_raster_meta(bnd_path)
        logger.info("  boundaries: %s", boundaries_meta)
    else:
        logger.info("  boundaries.tif absent — proceeding without it.")

    # ── Example truths ────────────────────────────────────────────────
    example_truths: Optional[gpd.GeoDataFrame] = None
    truths_path = d / "example_truths.geojson"
    if truths_path.exists():
        example_truths = gpd.read_file(truths_path)
        example_truths["plot_number"] = example_truths["plot_number"].astype(str)
        example_truths = example_truths.set_index("plot_number", drop=False)
        logger.info("  example_truths: %d records.", len(example_truths))
    else:
        logger.info("  example_truths.geojson absent — scoring disabled.")

    # ── Validation reports ────────────────────────────────────────────
    geom_report = _check_geometry(plots)
    crs_report  = _validate_crs(plots, imagery_meta, boundaries_meta)
    col_report  = _check_columns(plots)

    if not crs_report.ok:
        for w in crs_report.warnings:
            logger.warning("CRS: %s", w)

    if not geom_report.all_valid:
        logger.warning(
            "Geometry issues: %d invalid, %d null. "
            "These plots will be flagged automatically.",
            geom_report.invalid, geom_report.null,
        )

    village = VillageData(
        slug=d.name,
        village_dir=d,
        plots=plots,
        imagery_path=imagery_path,
        imagery_meta=imagery_meta,
        boundaries_path=boundaries_path,
        boundaries_meta=boundaries_meta,
        example_truths=example_truths,
        geom_report=geom_report,
        crs_report=crs_report,
        col_report=col_report,
    )

    if print_report:
        print(village.describe())

    return village


# ---------------------------------------------------------------------------
# Standalone diagnostic helper
# ---------------------------------------------------------------------------

def describe_village(village_dir: str | Path) -> None:
    """
    Load a village bundle and print the full diagnostic report.

    Convenience function for interactive / scripted inspection::

        from src.loader import describe_village
        describe_village("d:/Bhume/Malatavadi")
    """
    v = load_village(village_dir, print_report=True)
    return v


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------

def _human_size(path: Path) -> str:
    """Return a human-readable file size string."""
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"
