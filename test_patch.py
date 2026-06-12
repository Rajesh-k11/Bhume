"""
test_patch.py — Phase 3 validation script.

Extracts patches for a few plots and saves debug visualizations.
Run from d:\\Bhume:
    python test_patch.py
    python test_patch.py --village Vadnerbhairav --n 5
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.loader import load_village
from src.vision import (
    extract_patch,
    extract_boundary_patch,
    visualize_patch,
    save_patch_png,
)
from src.config import Config

OUT_DIR = Path(__file__).parent / "debug_patches"


def main(village_name: str = "Malatavadi", n_plots: int = 3) -> None:
    cfg = Config()
    village_dir = cfg.data_root / village_name
    OUT_DIR.mkdir(exist_ok=True)

    print(f"Loading {village_name} ...")
    village = load_village(village_dir, starter_kit_root=cfg.starter_kit_root)

    # Use example truth plots first (most informative), then fall back to first N
    sample_pns = list(village.example_truths.index) if village.has_truths else []
    sample_pns += [p for p in village.plots.index if p not in sample_pns]
    sample_pns = sample_pns[:n_plots]

    print(f"Extracting patches for {len(sample_pns)} plots: {sample_pns}")
    print(f"Output directory: {OUT_DIR}\n")

    for pn in sample_pns:
        geom = village.get_plot_geom(pn)
        props = village.get_plot_props(pn)

        patch = extract_patch(
            imagery_path=village.imagery_path,
            geom_4326=geom,
            pad_m=cfg.patch_pad_m,
            canny_low=cfg.canny_low,
            canny_high=cfg.canny_high,
            blur_kernel=cfg.blur_kernel,
        )

        if patch is None:
            print(f"  [{pn}] FAILED — no patch returned")
            continue

        # Polygon pixel coords summary
        poly_info = "no poly_px"
        if patch.poly_px is not None:
            cx, cy = patch.poly_px.centroid_px
            bx = patch.poly_px.bbox_px
            poly_info = (
                f"centroid=({cx:.1f},{cy:.1f})px  "
                f"bbox=({bx[0]:.0f},{bx[1]:.0f},{bx[2]:.0f},{bx[3]:.0f})px"
            )

        print(
            f"  [{pn}]  {patch.width}x{patch.height}px  "
            f"edge_density={patch.edge_density:.3f}  "
            f"edge_inside={patch.edge_density_inside():.3f}  "
            f"area_sqm={props.get('map_area_sqm', '?')}  {poly_info}"
        )

        # Save raw PNG
        save_patch_png(patch, OUT_DIR / f"{village_name}_{pn}_rgb.png")

        # Save 4-panel debug figure
        bnd_patch = None
        if village.has_boundaries:
            bnd_patch = extract_boundary_patch(
                village.boundaries_path, geom, pad_m=cfg.patch_pad_m
            )

        title = (
            f"Village={village_name}  Plot={pn}  "
            f"area={props.get('map_area_sqm','?'):.0f}m2  "
            f"edge_density={patch.edge_density:.3f}"
        )
        visualize_patch(
            patch,
            title=title,
            save_path=OUT_DIR / f"{village_name}_{pn}_debug.png",
            show=False,
        )

    print(f"\nDone. Saved to {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--village", default="Malatavadi")
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()
    main(args.village, args.n)
