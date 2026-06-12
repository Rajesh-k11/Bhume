# BhuMe Cadastral Boundary Correction System

Automated detection and correction of georeferencing errors in official Maharashtra land-record (7/12) parcel boundaries, using satellite imagery as the primary source of truth.

---

## Problem Statement

Official cadastral polygons in Maharashtra sit **metres away from the actual field boundaries** — a systematic artifact of old paper maps being georeferenced onto satellite imagery. For each plot in a village, this system:

1. Estimates a translation that moves the official polygon onto the real field edge visible in the satellite image.
2. Reports a calibrated confidence so reviewers know which corrections to trust.
3. Flags plots where imagery evidence is insufficient rather than making an unsupported correction.

---

## Architecture

```
d:\Bhume\
├── main.py               ← CLI entry point (argparse, logging, multi-village)
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py         ← All tunable parameters in one place (Config dataclass)
│   ├── loader.py         ← Village bundle loading & validation (VillageData)
│   ├── vision.py         ← Satellite image cropping, edge detection, CRS utils
│   ├── alignment.py      ← Shift estimation: global median + per-plot slot
│   ├── confidence.py     ← Multi-signal confidence scoring (CalibrationResult)
│   ├── predictor.py      ← Pipeline orchestrator (Predictor.run → GeoDataFrame)
│   └── output.py         ← Schema validation + predictions.geojson writer
├── Malatavadi/           ← Village bundle (input.geojson, imagery.tif, …)
└── Vadnerbhairav/        ← Village bundle
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Single source of truth for all constants. Override per-run via `Config(...)`. |
| `loader.py` | `load_village(dir)` → `VillageData`. CRS enforcement, file validation. |
| `vision.py` | `extract_patch()` → `ImagePatch` (RGB + Canny edges + edge density). CRS conversion helpers. |
| `alignment.py` | `estimate_global_shift()` (Phase 1) + `estimate_plot_shift_from_imagery()` (Phase 2 hook). `apply_shift_to_geom()` does UTM-aware geometry translation. |
| `confidence.py` | `estimate_confidence()` multiplies four independent factors: alignment quality × edge density × area consistency × shift magnitude penalty. |
| `predictor.py` | `Predictor.run(village_dir)` orchestrates the whole loop. Returns a contract-shaped GeoDataFrame. |
| `output.py` | `write_predictions()` validates schema and writes `predictions.geojson`. `print_summary()` shows a run overview. |
| `main.py` | CLI: `--village`, `--min-confidence`, `--max-shift`, `--dry-run`, `--score`. |

---

## Data Flow

```
input.geojson ──┐
imagery.tif  ──►│  loader.py  ──► VillageData
boundaries.tif ─┘
                                      │
                        ┌─────────────┴───────────────┐
                        │       predictor.py           │
                        │                              │
                        │  alignment.py                │
                        │  ├─ estimate_global_shift()  │
                        │  └─ estimate_plot_shift()    │
                        │                              │
                        │  vision.py                   │
                        │  └─ extract_patch()          │
                        │                              │
                        │  confidence.py               │
                        │  └─ estimate_confidence()    │
                        └──────────────────────────────┘
                                      │
                                 GeoDataFrame
                                      │
                              output.py ──► predictions.geojson
```

---

## Confidence Signal Design

Confidence is the **most important scored metric** (AUC measures whether high-confidence corrections are actually more accurate). We avoid flat confidence by combining four independent signals:

```
score = alignment_quality × edge_factor × area_factor × shift_penalty
```

| Factor | Source | Low value means |
|---|---|---|
| `alignment_quality` | How many truths / which method | Sparse evidence for the shift |
| `edge_factor` | Image edge pixel density | Featureless patch, can't verify |
| `area_factor` | `map_area` vs `recorded_area` | Polygon may be badly shaped |
| `shift_penalty` | Shift magnitude | Large shifts are less trustworthy |

A plot is **flagged** (not corrected) when the final score < `min_confidence_to_correct` (default 0.30).

---

## Phase Roadmap

| Phase | Status | Description |
|---|---|---|
| **1** | ✅ Done | Project foundation: modular structure, global median shift, multi-signal confidence, valid output |
| **2** | Planned | Per-plot template matching using `patch.edges` cross-correlated with rendered polygon boundary |
| **3** | Planned | Boundary-hint raster fusion (from `boundaries.tif`) |
| **4** | Planned | Spatial coherence: cluster plots by local shift for outlier detection |

---

## Setup

### Option A — uv (recommended, uses starter-kit's lock file)

```bash
cd d:\Bhume\bhume-starter-kit
uv sync
# run from project root:
uv run python ..\main.py --village d:\Bhume\Malatavadi --score
```

### Option B — pip

```bash
pip install -r d:\Bhume\requirements.txt
python d:\Bhume\main.py --village d:\Bhume\Malatavadi --score
```

---

## Usage

```bash
# Single village
python main.py --village d:/Bhume/Malatavadi

# Both villages
python main.py --village d:/Bhume/Malatavadi d:/Bhume/Vadnerbhairav

# With self-scoring (requires example_truths.geojson)
python main.py --village d:/Bhume/Malatavadi --score

# Validate inputs without running
python main.py --village d:/Bhume/Malatavadi --dry-run

# Tune parameters
python main.py --village d:/Bhume/Malatavadi \
    --min-confidence 0.35 \
    --max-shift 80 \
    --patch-pad 50 \
    --verbose
```

### Output

Each run writes `predictions.geojson` inside the village directory:

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": { "type": "MultiPolygon", "coordinates": [...] },
      "properties": {
        "plot_number": "142",
        "status": "corrected",
        "confidence": 0.612,
        "method_note": "method=global_median align_q=0.50 edge=0.80 area=0.92 shift_pen=0.85 → conf=0.612"
      }
    }
  ]
}
```

---

## Key Engineering Decisions

- **Satellite imagery is the primary source of truth.** The starter-kit's example truths are only used to bootstrap the global shift estimate; the per-plot confidence is always derived from the imagery itself.
- **Flag over guess.** When confidence is below threshold, the original geometry is returned unchanged (`status: "flagged"`). This protects calibration on the hidden test set.
- **UTM for all metric calculations.** Shifts and distances are computed in the local UTM zone (true metres), then reprojected back to EPSG:4326 for output.
- **No overfitting to example truths.** The global shift is one estimate; the confidence model does not use truth labels.
- **Config as single source of truth.** Every magic number lives in `config.py` and is overridable via CLI.
