"""Paths and constants shared by all scripts (one place, so the data split cannot drift between them)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"
FEATURES = DATA / "processed" / "features.pkl"
PREDICTIONS = DATA / "processed" / "predictions_test.pkl"
RESULTS = ROOT / "results"
FIGURES = ROOT / "paper" / "figures"

SENSORS = ["volt", "rotate", "pressure", "vibration"]
COMPS = ["comp1", "comp2", "comp3", "comp4"]
ERRORS = ["error1", "error2", "error3", "error4", "error5"]
HORIZONS = [24, 48, 72]
# chronological split: train Jan-Aug, validation Sep-Oct, test Nov-Dec 2015
TRAIN_END, VAL_END = pd.Timestamp("2015-09-01"), pd.Timestamp("2015-11-01")
SEED = 42
