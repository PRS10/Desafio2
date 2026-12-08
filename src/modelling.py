"""Building blocks shared by the experiments: data split, time-ordered CV, feature filter and model pipelines.

Used by train.py (E1), ablation.py (E1b) and explain.py (SHAP), so every experiment splits and builds
models the same way.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from config import SEED, TRAIN_END, VAL_END

SMOTE_RATIO = 0.25          # minority resampled to 25% of the majority (1:1 would add ~0.5M synthetic rows)
CORR_MAX = 0.95             # correlation filter threshold
SCALERS = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler}

# Hyperparameter grid (Guide 6), searched with the time-ordered CV of the training block (train.py, Stage B).
# Only the hyperparameters that matter most for each model; the first value of each list is the default.
GRID = {
    "LR": [{"C": c} for c in (1.0, 0.1, 0.01)],                              # regularisation strength
    "RF": [{"min_samples_leaf": k} for k in (20, 5, 50)],                     # tree size / overfitting
    "LightGBM": [{"num_leaves": n, "learning_rate": lr} for n in (63, 15) for lr in (0.05, 0.1)],
}


def is_extra(c):
    """Features we added (not in the professor's list): dropped first when two features are redundant."""
    return c.endswith(("_std_24h", "_range_8h")) or c in ("error_24h", "failure_cum", "age") \
        or c.startswith("model") or (c.startswith("error") and c[5:6].isdigit() and c.endswith("_24h"))


def split(df, h):
    """Chronological train/val/test with an h-hour gap so no label window crosses into the next block."""
    gap = pd.Timedelta(hours=h)
    d = df.dropna(subset=[f"y_{h}"])
    return (d[d.datetime <= TRAIN_END - gap], d[(d.datetime >= TRAIN_END) & (d.datetime <= VAL_END - gap)],
            d[d.datetime >= VAL_END])


def time_folds(d, h, n_splits=3):
    """Forward-chaining CV on the training block: n_splits+1 consecutive time blocks of equal length;
    fold k trains on blocks 0..k (minus the last h hours, whose labels look into block k+1) and validates
    on block k+1. Rows are machine-major, so sklearn's TimeSeriesSplit (row order) would split by machine."""
    t = d["datetime"].to_numpy()
    edges = pd.date_range(d["datetime"].min(), d["datetime"].max() + pd.Timedelta(hours=1), periods=n_splits + 2)
    gap = np.timedelta64(h, "h")
    return [(np.flatnonzero(t <= edges[k] - gap), np.flatnonzero((t >= edges[k]) & (t < edges[k + 1])))
            for k in range(1, n_splits + 1)]


def select_features(train, feats):
    """Correlation filter fitted on train: drop a feature if |r| > CORR_MAX with one already kept."""
    order = [c for c in feats if not is_extra(c)] + [c for c in feats if is_extra(c)]
    order = [c for c in order if train[c].std() > 0]
    corr = train[order].sample(min(len(train), 200_000), random_state=SEED).corr().abs()
    kept = []
    for c in order:
        if not any(corr.loc[c, k] > CORR_MAX for k in kept):
            kept.append(c)
    return kept


def score(pipe, X):
    """Ranking score of a fitted pipeline. LightGBM: the raw margin (log-odds). Its predict_proba saturates in
    float64 (below 1e-6 for ~98% of hours with 63 leaves / learning rate 0.1), creating ties that lowered the
    test PR-AUC of comp1 at 48 h from 0.63 to 0.27. Other models: logit of predict_proba."""
    est = pipe["model"] if isinstance(pipe, Pipeline) else pipe    # a pipeline or a bare fitted model
    if hasattr(est, "booster_"):
        return pipe.predict(X, raw_score=True)
    p = np.clip(pipe.predict_proba(X)[:, 1], 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def make(model, imbalance, scaler=None, pca=False, params=None):
    """Pipeline [scaler] -> [PCA] -> [SMOTE] -> model; `params` overrides the model's default hyperparameters.
    SMOTE sits inside the pipeline, so it only ever resamples the data passed to fit (training data)."""
    steps = []
    if scaler:
        steps.append(("scale", scaler()))
    if pca:
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    if imbalance == "smote":
        # shortcut: plain SMOTE interpolates one-hot/count columns; upgrade to SMOTENC if it matters
        steps.append(("smote", SMOTE(sampling_strategy=SMOTE_RATIO, random_state=SEED)))
    cw = "balanced" if imbalance == "class_weight" else None
    est = {
        "LR": lambda: LogisticRegression(max_iter=2000, class_weight=cw),
        "RF": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_samples=0.3,
                                             class_weight=cw, n_jobs=-1, random_state=SEED),
        "LightGBM": lambda: LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                                           class_weight=cw, n_jobs=-1, random_state=SEED, verbose=-1),
    }[model]()
    est.set_params(**(params or {}))
    return Pipeline(steps + [("model", est)])
