"""Experiment E1 (Plano_AAUTIA_PLNTDIA.docx): preprocessing steps 2-5 of the course guide + model comparison.

Stage A (H=24 h, scored on validation): scaler (Standard / MinMax / Standard+PCA) for LR and
imbalance handling (class_weight vs SMOTE) for LR, RF and LightGBM.
Stage B (H=24/48/72 h): best imbalance option per model -> forward-chaining CV on train (time folds
with an H-hour gap), fit on train, calibration + alert threshold on validation, final metrics on test.
Baseline R1 (number of errors in the last 24 h, no learning) is scored the same way.
Calibration: Platt (sigmoid on the score's logit) or isotonic, chosen per model and horizon by the Brier
score of a 2-fold time cross-fit inside the validation block (fit on one month, score on the other), then
refitted on the whole validation block. Afterwards p_24 <= p_48 <= p_72 is enforced (cumulative max).
Stage C: per-component probabilities (4 components x 3 horizons) with the model chosen for each horizon,
the same calibration rule and the same horizon coherence; "right part" = share of test failures whose
most likely component, 24 h before, is the one that failed.

All fitted steps (feature filter, scaler, PCA, SMOTE) see training data only.
Usage: .venv/bin/python src/train.py  ->  results/e1_*.csv, dataset/processed/predictions_test.pkl
"""
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from config import COMPS, DATA, FEATURES, HORIZONS, PREDICTIONS, RESULTS, SEED, TRAIN_END, VAL_END

SMOTE_RATIO = 0.25          # minority resampled to 25% of the majority (1:1 would add ~0.5M synthetic rows)
CORR_MAX = 0.95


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


def make(model, imbalance, scaler=None, pca=False):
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
    return Pipeline(steps + [("model", est)])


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


def scores(y, p, thr):
    yhat = p >= thr
    brier = brier_score_loss(y, p) if p.max() <= 1 else np.nan   # R1 outputs counts, not probabilities
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p), "Brier": brier,
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
            "F1": f1_score(y, yhat), "FPR": float((yhat & (y == 0)).sum() / (y == 0).sum())}


class Calibrator:
    """Maps a model score to a probability: 'platt' (logistic regression on logit(score)) or 'isotonic'."""

    def __init__(self, method):
        self.method = method

    @staticmethod
    def _logit(s):
        s = np.clip(s, 1e-6, 1 - 1e-6)
        return np.log(s / (1 - s))[:, None]

    def fit(self, s, y):
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
        else:
            self.m = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(s), y)
        return self

    def predict(self, s):
        return self.m.predict(s) if self.method == "isotonic" else self.m.predict_proba(self._logit(s))[:, 1]


def choose_calibration(dates, s, y):
    """Brier of each method in a 2-fold time cross-fit on validation (first half <-> second half);
    the best one is refitted on all of validation. Scoring on the fitting data would favour isotonic."""
    first = (dates < dates.min() + (dates.max() - dates.min()) / 2).to_numpy()
    brier = {}
    for method in ("platt", "isotonic"):
        se = sum(((Calibrator(method).fit(s[a], y[a]).predict(s[b]) - y[b]) ** 2).sum()
                 for a, b in ((first, ~first), (~first, first)))
        brier[method] = se / len(y)
    method = min(brier, key=brier.get)
    return Calibrator(method).fit(s, y), method, brier


def ece(y, p, bins=10):
    """Expected calibration error: |mean predicted - observed rate| over 10 equal-width bins, weighted."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean() for k in range(bins) if (idx == k).any()))


def coherent(P, cols):
    """Cumulative max over horizons: failing within 24 h implies failing within 48 h and 72 h."""
    before = float((P[cols].diff(axis=1).iloc[:, 1:] < 0).any(axis=1).mean())
    P[cols] = np.maximum.accumulate(P[cols].to_numpy(), axis=1)
    return before


def fit_calibrated(m, cfg, feats, tr, va, tb, y):
    """Fit on train, choose + fit the calibration on validation; calibrated scores for val and the whole test block."""
    sc = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler}.get(cfg.scaler)
    pipe = make(m, cfg.imbalance, sc, cfg.PCA).fit(tr[feats], tr[y])
    s_va = pipe.predict_proba(va[feats])[:, 1]
    cal, method, brier = choose_calibration(va["datetime"], s_va, va[y].to_numpy())
    p_tb = pd.Series(cal.predict(pipe.predict_proba(tb[feats])[:, 1]), index=tb.index)
    return pipe, cal.predict(s_va), p_tb, method, brier


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f1[:-1])])


def main():
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_pickle(FEATURES)
    all_feats = [c for c in df if not c.startswith("y_") and c not in ("machineID", "datetime")]

    # ---------- Stage A: preprocessing choices on H=24, scored on validation PR-AUC
    tr, va, te = split(df, 24)
    feats = select_features(tr, all_feats)
    print(f"feature selection: {len(all_feats)} -> {len(feats)} (dropped: {sorted(set(all_feats) - set(feats))})")
    for name, part in [("train", tr), ("val", va), ("test", te)]:
        print(f"  {name}: {len(part):,} rows, positives {part.y_24.mean():.2%}")
    variants = [("LR", imb, sc, pca) for imb in ("class_weight", "smote")
                for sc, pca in ((StandardScaler, False), (MinMaxScaler, False), (StandardScaler, True))]
    variants += [(m, imb, None, False) for m in ("RF", "LightGBM") for imb in ("class_weight", "smote")]
    rows = []
    for m, imb, sc, pca in variants:
        t0 = time.time()
        pipe = make(m, imb, sc, pca).fit(tr[feats], tr.y_24)
        p = pipe.predict_proba(va[feats])[:, 1]
        rows.append({"model": m, "imbalance": imb, "scaler": sc.__name__ if sc else "-", "PCA": pca,
                     "n_components": pipe["pca"].n_components_ if pca else len(feats),
                     "val PR-AUC": average_precision_score(va.y_24, p), "val ROC-AUC": roc_auc_score(va.y_24, p),
                     "fit s": round(time.time() - t0)})
        print("  A", rows[-1])
    a = pd.DataFrame(rows)
    a.to_csv(RESULTS / "e1_stageA_preprocessing.csv", index=False)
    best = a.sort_values("val PR-AUC").groupby("model").tail(1).set_index("model")
    print(a.round(4).to_string(index=False))

    # ---------- Stage B: all horizons, CV on train, calibration + threshold on val, test
    out, preds, chosen = [], {}, {}
    tb = df[df.datetime >= VAL_END]          # whole test block: predictions exist even where the label does not
    for h in HORIZONS:
        tr, va, te = split(df, h)
        y = f"y_{h}"
        preds_h = {}
        for m, cfg in best.iterrows():
            sc = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler}.get(cfg.scaler)
            cv = [average_precision_score(tr[y].iloc[v], make(m, cfg.imbalance, sc, cfg.PCA)
                                          .fit(tr[feats].iloc[t], tr[y].iloc[t]).predict_proba(tr[feats].iloc[v])[:, 1])
                  for t, v in time_folds(tr, h)]
            _, pv, p_tb, method, cbrier = fit_calibrated(m, cfg, feats, tr, va, tb, y)
            thr = best_threshold(va[y], pv)
            p = p_tb.loc[te.index].to_numpy()
            ev_recall, lead = event_metrics(te, p, thr, h)
            out.append({"H": h, "model": m, "imbalance": cfg.imbalance, "CV PR-AUC": np.mean(cv), "CV sd": np.std(cv),
                        "calibration": method, "val Brier platt": cbrier["platt"], "val Brier isotonic": cbrier["isotonic"],
                        "threshold": thr, **scores(te[y].values, p, thr), "ECE": ece(te[y].values, p),
                        "p = 0 (%)": 100 * float((p == 0).mean()), "event recall": ev_recall, "median lead h": lead})
            preds_h[m] = p_tb
            print("  B", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[-1].items()})
        # baseline R1: alert on recent errors (no learning); threshold chosen on validation like the models
        thr = best_threshold(va[y], va["error_24h"])
        ev_recall, lead = event_metrics(te, te["error_24h"].to_numpy(), thr, h)
        out.append({"H": h, "model": "R1 errors 24h", "imbalance": "-", "CV PR-AUC": np.nan, "CV sd": np.nan,
                    "threshold": thr, **scores(te[y].values, te["error_24h"].to_numpy(), thr), "event recall": ev_recall, "median lead h": lead})
        print("  B", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[-1].items()})
        b = pd.DataFrame(out)
        chosen[h] = b.loc[b[b.H == h]["CV PR-AUC"].idxmax(), "model"]   # chosen on train CV, never on test
        preds[f"p_{h}"] = preds_h[chosen[h]]
    b = pd.DataFrame(out)
    b.to_csv(RESULTS / "e1_stageB_models.csv", index=False)
    print(b.round(4).to_string(index=False))

    # ---------- Stage C: per-component probabilities with the model chosen for each horizon
    comp_rows = []
    for h in HORIZONS:
        tr, va, te = split(df, h)
        m, cfg = chosen[h], best.loc[chosen[h]]
        for c in COMPS:
            y = f"y_{h}_{c}"
            _, _, p_tb, method, _ = fit_calibrated(m, cfg, feats, tr, va, tb, y)
            p = p_tb.loc[te.index].to_numpy()
            comp_rows.append({"H": h, "component": c, "model": m, "calibration": method,
                              "test positives %": 100 * te[y].mean(), "PR-AUC": average_precision_score(te[y], p),
                              "ROC-AUC": roc_auc_score(te[y], p), "Brier": brier_score_loss(te[y], p),
                              "ECE": ece(te[y].values, p)})
            preds[f"p_{h}_{c}"] = p_tb
            print("  C", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in comp_rows[-1].items()}, flush=True)

    # ---------- coherence across horizons, then save for the planning phase
    P = tb[["machineID", "datetime"]].join(pd.DataFrame(preds))
    viol = {"any component": coherent(P, [f"p_{h}" for h in HORIZONS])}
    for c in COMPS:
        viol[c] = coherent(P, [f"p_{h}_{c}" for h in HORIZONS])
    print("rows violating p_24 <= p_48 <= p_72 before the cumulative max:", {k: f"{v:.1%}" for k, v in viol.items()})
    after = []
    for h in HORIZONS:   # metrics of the chosen model after coherence (labelled test rows only)
        te = split(df, h)[2]
        p = P.loc[te.index, f"p_{h}"].to_numpy()
        after.append({"H": h, "model": chosen[h], "violations before %": 100 * viol["any component"],
                      "PR-AUC": average_precision_score(te[f"y_{h}"], p), "Brier": brier_score_loss(te[f"y_{h}"], p),
                      "ECE": ece(te[f"y_{h}"].values, p)})
    pd.DataFrame(after).to_csv(RESULTS / "e1_coherent.csv", index=False)
    print(pd.DataFrame(after).round(4).to_string(index=False))

    # does the most likely component point to the part that actually failed? (24 h before each test failure)
    fail = pd.read_csv(DATA / "PdM_failures.csv", parse_dates=["datetime"])
    ev = fail[fail.datetime >= VAL_END + pd.Timedelta(hours=24)].groupby(["machineID", "datetime"])["failure"].apply(set)
    at = P.set_index(["machineID", "datetime"])
    for r in comp_rows:
        r["right part 24 h before %"] = np.nan
    for h in HORIZONS:
        cols = [f"p_{h}_{c}" for c in COMPS]
        hits = [COMPS[int(np.argmax(at.loc[(mid, T - pd.Timedelta(hours=24)), cols].to_numpy()))] in parts
                for (mid, T), parts in ev.items() if (mid, T - pd.Timedelta(hours=24)) in at.index]
        for r in comp_rows:
            if r["H"] == h:
                r["right part 24 h before %"] = 100 * float(np.mean(hits))
        print(f"  H={h}: most likely component = failed component in {np.mean(hits):.1%} of {len(hits)} test failures")
    cdf = pd.DataFrame(comp_rows)
    cdf.to_csv(RESULTS / "e1_components.csv", index=False)
    print(cdf.round(4).to_string(index=False))
    P.to_pickle(PREDICTIONS)
    pd.Series(feats).to_csv(RESULTS / "selected_features.csv", index=False, header=["feature"])


if __name__ == "__main__":
    main()
