"""Probability calibration (slides AAUTIA_01, 13-14): a model score is not a probability until it is calibrated.

Platt scaling (a sigmoid on the model score, 2 parameters; the score is modelling.score) is fitted on the validation block. Isotonic
regression is fitted too, only for comparison: its Brier score (2-fold time cross-fit inside validation, fit
on one month, score on the other) is never better by more than ~0.0003, but as a step function it maps most
hours to the same value (p = 0 for up to 98% of test hours), which leaves machines tied in the planning
ranking. Platt is strictly increasing, so it keeps the model's ranking, and with only 2 parameters it
overfits less when positives are few (Niculescu-Mizil & Caruana, 2005). `coherent` enforces
p_24 <= p_48 <= p_72.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modelling import SCALERS, make, score


class Calibrator:
    """Maps a model score (modelling.score: log-odds or margin) to a probability: 'platt' (logistic regression
    on the score, 2 parameters) or 'isotonic' (step function)."""

    def __init__(self, method):
        self.method = method

    def fit(self, s, y):
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
        else:
            self.m = make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=1000)).fit(s[:, None], y)
        return self

    def predict(self, s):
        return self.m.predict(s) if self.method == "isotonic" else self.m.predict_proba(s[:, None])[:, 1]


def calibrate(dates, s, y):
    """Platt fitted on all of validation. Also returns the Brier of Platt and isotonic in a 2-fold time
    cross-fit on validation (first half <-> second half), reported to show the choice costs nothing."""
    first = (dates < dates.min() + (dates.max() - dates.min()) / 2).to_numpy()
    brier = {}
    for method in ("platt", "isotonic"):
        se = sum(((Calibrator(method).fit(s[a], y[a]).predict(s[b]) - y[b]) ** 2).sum()
                 for a, b in ((first, ~first), (~first, first)))
        brier[method] = se / len(y)
    return Calibrator("platt").fit(s, y), "platt", brier


def fit_calibrated(m, cfg, params, feats, tr, va, tb, y):
    """Fit on train, calibrate on validation; calibrated scores for val and the whole test block.
    `cfg` is the Stage A row of model m (imbalance, scaler, PCA); `params` its hyperparameters from the grid."""
    pipe = make(m, cfg.imbalance, SCALERS.get(cfg.scaler), cfg.PCA, params).fit(tr[feats], tr[y])
    s_va = score(pipe, va[feats])
    cal, method, brier = calibrate(va["datetime"], s_va, va[y].to_numpy())
    p_tb = pd.Series(cal.predict(score(pipe, tb[feats])), index=tb.index)
    return pipe, cal.predict(s_va), p_tb, method, brier


def coherent(P, cols):
    """Cumulative max over horizons: failing within 24 h implies failing within 48 h and 72 h.
    Changes P in place; returns the share of rows that violated the order before."""
    before = float((P[cols].diff(axis=1).iloc[:, 1:] < 0).any(axis=1).mean())
    P[cols] = np.maximum.accumulate(P[cols].to_numpy(), axis=1)
    return before
