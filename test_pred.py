import sys
from pathlib import Path
sys.path.insert(0, 'd:/Bhume')
from src.loader import load_village
from src.predictor import Predictor

pred = Predictor()
village = load_village('d:/Bhume/Malatavadi', starter_kit_root='d:/Bhume/bhume-starter-kit')
global_shift = pred._compute_global_shift(village)

with __import__('rasterio').open(village.imagery_path) as img_src:
    for pn in ['1177', '1763', '1966']:
        res = pred._predict_one_plot(pn, village, img_src, global_shift)
        print(f'Plot {pn}: {res.status} (conf={res.confidence}) -> {res.method_note}')
