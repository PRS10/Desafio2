"""Paths and constants shared by all scripts (one place, so the data split cannot drift between them)."""
import os
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "raw"                 # the 5 original CSV files (+ Dataset.xlsx)
PROCESSED = ROOT / "dataset" / "processed"      # generated, not versioned
FEATURES = PROCESSED / "features.pkl"
PREDICTIONS = PROCESSED / "predictions_test.pkl"
RESULTS = ROOT / "results"
RES_E1 = RESULTS / "e1_previsao"                # train.py: models, calibration, components
RES_E1B = RESULTS / "e1b_cenarios"              # ablation.py: scenarios, feature relevance, horizon
RES_SHAP = RESULTS / "shap"                     # explain.py
RES_DATA = RESULTS / "dados"                    # dataset figure, feature catalogue
FIGURES = ROOT / "paper" / "figures"
for _d in (PROCESSED, RES_E1, RES_E1B, RES_SHAP, RES_DATA, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

SENSORS = ["volt", "rotate", "pressure", "vibration"]
COMPS = ["comp1", "comp2", "comp3", "comp4"]
ERRORS = ["error1", "error2", "error3", "error4", "error5"]
HORIZONS = [24, 48, 72]
# chronological split: train Jan-Aug, validation Sep-Oct, test Nov-Dec 2015
TRAIN_END, VAL_END = pd.Timestamp("2015-09-01"), pd.Timestamp("2015-11-01")
SEED = 42
# figures use LaTeX fonts (same as the paper) when LaTeX is installed; the Docker image has none
USE_TEX = shutil.which("latex") is not None and not os.environ.get("NO_LATEX")
