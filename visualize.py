"""
visualize.py — Optional debugging tool to visualize plot corrections.

Usage:
    python visualize.py --village d:/Bhume/Malatavadi --plot 1177
"""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from src.loader import load_village
from src.config import Config
from src.vision import extract_patch
from src.alignment import apply_shift_to_geom, DistanceTransformStrategy
from src.predictor import Predictor

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--village", required=True)
    parser.add_argument("--plot", required=True)
    args = parser.parse_args()

    cfg = Config()
    pred = Predictor(cfg=cfg)
    village = load_village(Path(args.village), starter_kit_root=cfg.starter_kit_root)
    geom = village.get_plot_geom(args.plot)
    
    global_shift = pred._compute_global_shift(village)

    with rasterio.open(village.imagery_path) as src:
        result = pred._predict_one_plot(args.plot, village, src, global_shift)
        patch = extract_patch(
            village.imagery_path, geom, pad_m=cfg.patch_pad_m,
            canny_low=cfg.canny_low, canny_high=cfg.canny_high,
            blur_kernel=cfg.blur_kernel
        )

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # 1. Image + Polygons
    ax = axes[0]
    ax.imshow(patch.data)
    ax.set_title(f"Plot {args.plot} Overlay")
    
    # Draw original in red
    if patch.transform:
        inv = ~patch.transform
        orig_xs, orig_ys = [], []
        for x, y in geom.exterior.coords:
            px, py = inv * (x, y)
            orig_xs.append(px)
            orig_ys.append(py)
        ax.plot(orig_xs, orig_ys, color='red', label="Original", linewidth=2)
        
        # Draw corrected in green
        if result.status == "corrected":
            corr_xs, corr_ys = [], []
            for x, y in result.geometry.exterior.coords:
                px, py = inv * (x, y)
                corr_xs.append(px)
                corr_ys.append(py)
            ax.plot(corr_xs, corr_ys, color='#00FF00', label="Corrected", linewidth=2)
            
    ax.legend()
    
    # 2. Edge Map
    ax = axes[1]
    ax.imshow(patch.edge_map, cmap='gray')
    ax.set_title(f"Edge Map (Density: {patch.edge_density:.2f})")
    
    plt.suptitle(f"Prediction: {result.status} (Conf: {result.confidence:.2f})\n{result.method_note}", fontsize=10)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
