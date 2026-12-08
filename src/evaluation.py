"""Evaluation metrics: per hour (PR-AUC, Brier, ...), per failure event (detection, lead time) and calibration (ECE)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def scores(y, p, thr):
    """Per-hour metrics; `thr` turns probabilities into alerts (precision, recall, F1, false-positive rate)."""
    yhat = p >= thr
    brier = brier_score_loss(y, p) if p.max() <= 1 else np.nan   # R1 outputs counts, not probabilities
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p), "Brier": brier,
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
            "F1": f1_score(y, yhat), "FPR": float((yhat & (y == 0)).sum() / (y == 0).sum())}


def best_threshold(y, p):
    """Alert threshold that maximises F1 (chosen on validation, never on test)."""
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f1[:-1])])


def event_metrics(test, p, thr, h):
    """Per failure in the test block: detected if any alert in [T-h, T-1]; lead time of the first alert."""
    fails = test.loc[test[f"y_{h}"] == 1].copy()
    fails["alert"] = p[test[f"y_{h}"].values == 1] >= thr
    events = test.loc[test["failure_hours_since"] == 0, ["machineID", "datetime"]]
    leads, detected = [], 0
    for m, T in events.itertuples(index=False):
        win = fails[(fails.machineID == m) & (fails.datetime >= T - pd.Timedelta(hours=h)) & (fails.datetime < T)]
        if len(win) and win.alert.any():
            detected += 1
            leads.append((T - win.loc[win.alert, "datetime"].min()) / pd.Timedelta(hours=1))
    return detected / max(len(events), 1), float(np.median(leads)) if leads else np.nan


def ece(y, p, bins=10):
    """Expected calibration error: |mean predicted - observed rate| over 10 equal-width bins, weighted."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean() for k in range(bins) if (idx == k).any()))
