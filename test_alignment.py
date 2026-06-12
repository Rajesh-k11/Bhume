"""
test_alignment.py — Phase 5 validation.

Tests NCC and distance-transform alignment on known example-truth plots.
Run: python test_alignment.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from src.config import Config
from src.loader import load_village
from src.vision import extract_patch, extract_boundary_patch
from src.alignment import (
    estimate_global_shift,
    estimate_plot_shift_from_imagery,
    apply_shift_to_geom,
    NCCTemplateStrategy,
    DistanceTransformStrategy,
)


def main() -> None:
    cfg = Config()
    village = load_village("d:/Bhume/Malatavadi", starter_kit_root=cfg.starter_kit_root)

    global_shift = estimate_global_shift(village.plots, village.example_truths)
    print(f"Global shift: {global_shift}\n")

    truths = village.example_truths
    print(f"{'Plot':>6}  {'Method':<28}  {'dx_m':>7}  {'dy_m':>7}  "
          f"{'|shift|':>8}  {'quality':>7}  {'score':>7}  {'IoU-gain':>9}")
    print("-" * 90)

    strategies = [
        NCCTemplateStrategy(search_radius_m=12.0, step_m=1.0),
        DistanceTransformStrategy(search_radius_m=12.0, step_m=1.5),
    ]

    for pn in truths.index:
        geom  = village.get_plot_geom(pn)
        truth = truths.loc[pn, "geometry"]

        # Boundary hint
        bnd = extract_boundary_patch(village.boundaries_path, geom, pad_m=30)
        hint = bnd.data if bnd else None

        # Patch with fused edges
        patch = extract_patch(
            village.imagery_path, geom, pad_m=cfg.patch_pad_m,
            canny_low=cfg.canny_low, canny_high=cfg.canny_high,
            blur_kernel=cfg.blur_kernel,
            boundary_hint_raw=hint, hint_weight=0.3,
        )

        for strategy in strategies:
            result = estimate_plot_shift_from_imagery(
                geom_4326=geom, patch=patch,
                boundary_patch=bnd,
                global_shift=global_shift,
                max_shift_m=cfg.max_shift_m,
                min_edge_density=cfg.min_edge_density,
                strategies=[strategy],
            )

            # Compute IoU improvement
            original_iou = _iou(geom, truth)
            corrected    = apply_shift_to_geom(geom, result.dx_m, result.dy_m)
            corrected_iou = _iou(corrected, truth)

            print(
                f"{pn:>6}  {result.method:<28}  "
                f"{result.dx_m:>7.2f}  {result.dy_m:>7.2f}  "
                f"{result.shift_magnitude_m:>8.2f}  "
                f"{result.quality:>7.3f}  {result.score:>7.4f}  "
                f"{corrected_iou - original_iou:>+9.4f}"
            )
        print()


def _iou(a, b) -> float:
    try:
        inter = a.intersection(b).area
        union = a.union(b).area
        return inter / union if union > 0 else 0.0
    except Exception:
        return 0.0


if __name__ == "__main__":
    main()
