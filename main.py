"""
main.py — CLI entry point for the BhuMe boundary correction pipeline.

Usage
-----
Process one village:

    python main.py --village d:/Bhume/Malatavadi

Process both villages:

    python main.py --village d:/Bhume/Malatavadi d:/Bhume/Vadnerbhairav

Override configuration:

    python main.py --village d:/Bhume/Malatavadi \\
        --patch-pad 50 \\
        --min-confidence 0.35 \\
        --max-shift 80

Dry-run (validate inputs only, don't write output):

    python main.py --village d:/Bhume/Malatavadi --dry-run

Self-score (prints Scorecard if example_truths.geojson is present):

    python main.py --village d:/Bhume/Malatavadi --score
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project src/ directory is importable when running main.py
# directly from d:\Bhume\
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import Config, STARTER_KIT_ROOT
from src.output import print_summary, write_predictions
from src.predictor import Predictor


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _configure_logging(verbose: bool = False) -> None:
    """Configure root logger with console output."""
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s: %(message)s"
    datefmt = "%H:%M:%S"
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)
    # Quieten noisy third-party loggers
    for lib in ("rasterio", "fiona", "pyproj", "shapely"):
        logging.getLogger(lib).setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python main.py",
        description=(
            "BhuMe cadastral boundary correction pipeline.\n"
            "Reads a village bundle (input.geojson + imagery.tif) and writes "
            "a contract-valid predictions.geojson."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument(
        "--village",
        nargs="+",
        required=True,
        metavar="DIR",
        help="Path(s) to village bundle directory(ies). "
             "Example: --village d:/Bhume/Malatavadi d:/Bhume/Vadnerbhairav",
    )
    p.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "Output path for predictions.geojson.  Defaults to "
            "<village_dir>/predictions.geojson."
        ),
    )
    p.add_argument(
        "--patch-pad",
        type=float,
        default=None,
        metavar="METRES",
        help=f"Image patch padding in metres (default: {Config().patch_pad_m}).",
    )
    p.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "Minimum confidence threshold for a 'corrected' prediction "
            f"(default: {Config().min_confidence_to_correct})."
        ),
    )
    p.add_argument(
        "--max-shift",
        type=float,
        default=None,
        metavar="METRES",
        help=f"Maximum accepted shift magnitude in metres (default: {Config().max_shift_m}).",
    )
    p.add_argument(
        "--search-radius",
        type=float,
        default=None,
        metavar="METRES",
        help=f"Search radius for local template matching (default: {Config().search_radius_m}).",
    )
    p.add_argument(
        "--grid-step",
        type=float,
        default=None,
        metavar="METRES",
        help=f"Grid search step size (default: {Config().grid_step_m}).",
    )
    p.add_argument(
        "--neighbor-sigma",
        type=float,
        default=None,
        metavar="METRES",
        help=f"Exponential decay scale for neighbor consistency penalty (default: {Config().neighbor_sigma_m}).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and validate inputs only; do not run predictions or write output.",
    )
    p.add_argument(
        "--score",
        action="store_true",
        help="After writing predictions, self-score against example_truths.geojson "
             "(requires the bhume starter kit to be present).",
    )
    p.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return p


# ---------------------------------------------------------------------------
# Processing one village
# ---------------------------------------------------------------------------

def process_village(
    village_dir: Path,
    cfg: Config,
    output_path: Path | None,
    dry_run: bool,
    do_score: bool,
) -> bool:
    """
    Run the pipeline for one village directory.

    Returns
    -------
    bool
        True on success, False if an error was encountered.
    """
    logger.info("=" * 60)
    logger.info("Village: %s", village_dir.name)
    logger.info("=" * 60)

    if dry_run:
        # Validate inputs only
        from src.loader import load_village
        try:
            village = load_village(
                village_dir,
                starter_kit_root=cfg.starter_kit_root,
                print_report=True,
            )
            logger.info("[DRY-RUN] Inputs valid. %s", village)
        except Exception as exc:
            logger.error("[DRY-RUN] Load failed: %s", exc)
            return False
        return True

    try:
        predictor = Predictor(cfg=cfg)
        predictions = predictor.run(village_dir)
    except Exception as exc:
        logger.error("Prediction failed for %s: %s", village_dir.name, exc, exc_info=True)
        return False

    # --- Determine output path ---
    out_path = output_path or (village_dir / "predictions.geojson")

    try:
        write_predictions(predictions, out_path)
        print_summary(predictions, village_slug=village_dir.name)
    except Exception as exc:
        logger.error("Failed to write predictions: %s", exc, exc_info=True)
        return False

    # --- Optional self-score ---
    if do_score:
        _run_score(village_dir, out_path, cfg)

    return True


def _run_score(village_dir: Path, predictions_path: Path, cfg: Config) -> None:
    """Self-score using the starter kit's score() function."""
    try:
        sys.path.insert(0, str(cfg.starter_kit_root))
        from bhume import load, score  # type: ignore[import]

        village = load(str(village_dir))
        if village.example_truths is None:
            logger.info("No example_truths found — skipping self-score.")
            return

        pred_gdf = __import__("geopandas").read_file(predictions_path)
        scorecard = score(pred_gdf, village)
        print("\n" + str(scorecard) + "\n")

    except ImportError:
        logger.warning(
            "Could not import bhume starter kit from %s — "
            "scoring skipped.  Make sure the kit is present.",
            cfg.starter_kit_root,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Scoring failed: %s", exc)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """
    CLI entry point.

    Returns
    -------
    int
        Exit code (0 = success, 1 = one or more failures).
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)

    # Build config from CLI overrides
    cfg_kwargs: dict = {}
    if args.patch_pad is not None:
        cfg_kwargs["patch_pad_m"] = args.patch_pad
    if args.min_confidence is not None:
        cfg_kwargs["min_confidence_to_correct"] = args.min_confidence
    if args.max_shift is not None:
        cfg_kwargs["max_shift_m"] = args.max_shift
    if args.search_radius is not None:
        cfg_kwargs["search_radius_m"] = args.search_radius
    if args.grid_step is not None:
        cfg_kwargs["grid_step_m"] = args.grid_step
    if args.neighbor_sigma is not None:
        cfg_kwargs["neighbor_sigma_m"] = args.neighbor_sigma
        
    cfg = Config(**cfg_kwargs)

    failures = 0
    for village_str in args.village:
        village_dir = Path(village_str).resolve()
        if not village_dir.is_dir():
            logger.error("Village directory not found: %s", village_dir)
            failures += 1
            continue

        # When multiple villages are processed, output always goes to the
        # village directory (the --output flag only applies when a single
        # village is specified).
        out = Path(args.output) if (args.output and len(args.village) == 1) else None

        ok = process_village(
            village_dir=village_dir,
            cfg=cfg,
            output_path=out,
            dry_run=args.dry_run,
            do_score=args.score,
        )
        if not ok:
            failures += 1

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
