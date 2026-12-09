"""Experiment E1 (Plano_AAUTIA_PLNTDIA.docx): preprocessing, model comparison, calibration, components.

Stage A (H=24 h, scored on validation): scaler (Standard / MinMax / Standard+PCA) for LR and
    imbalance handling (class_weight vs SMOTE) for LR, RF and LightGBM.
Stage B (H=24/48/72 h): for each model, hyperparameter grid (modelling.GRID) scored by the time-ordered
    CV of the training block; the best configuration is fitted on train, calibrated and thresholded on
    validation, and scored on test. The model with the best CV is chosen per horizon. Rules R1 (errors in
    the last 24 h) and R2 (any error in the last 24 h), with no learning, are scored the same way.
Stage C: the model chosen for each horizon, fitted per component (4 x 3 models); hyperparameters are
    searched again per component with the same CV (the best ones for the overall label can fail for a
    component: comp1 at 48 h fell to PR-AUC 0.27 with the overall choice).
Finally p_24 <= p_48 <= p_72 is enforced and the test predictions are saved for the planning phase.

Building blocks: modelling.py (split, CV, pipeline, grid), calibration.py, evaluation.py.
All fitted steps (feature filter, scaler, PCA, SMOTE, calibration) see training/validation data only.
Usage: .venv/bin/python src/train.py  ->  results/e1_previsao/*.csv, dataset/processed/predictions_test.pkl
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from calibration import coherent, fit_calibrated
from config import COMPS, FEATURES, HORIZONS, PREDICTIONS, RES_E1, VAL_END
from evaluation import best_threshold, ece, event_metrics, scores
from modelling import GRID, SCALERS, make, score, select_features, split, time_folds


def show(tag, row):
    print(f"  {tag}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def stage_a(df, all_feats):
    """Preprocessing choices on H = 24 h, scored on validation PR-AUC. Returns the selected features and,
    per model, the best imbalance/scaler/PCA option."""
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
        p = score(pipe, va[feats])
        rows.append({"model": m, "imbalance": imb, "scaler": sc.__name__ if sc else "-", "PCA": pca,
                     "n_components": pipe["pca"].n_components_ if pca else len(feats),
                     "val PR-AUC": average_precision_score(va.y_24, p), "val ROC-AUC": roc_auc_score(va.y_24, p),
                     "fit s": round(time.time() - t0)})
        show("A", rows[-1])
    a = pd.DataFrame(rows)
    a.to_csv(RES_E1 / "e1_stageA_preprocessing.csv", index=False)
    print(a.round(4).to_string(index=False))
    return feats, a.sort_values("val PR-AUC").groupby("model").tail(1).set_index("model")


def grid_search(m, cfg, tr, feats, y, folds):
    """Time-ordered CV PR-AUC of every hyperparameter configuration of model m (never uses val or test)."""
    rows = []
    for params in GRID[m]:
        t0 = time.time()
        cv = [average_precision_score(tr[y].iloc[v], score(make(m, cfg.imbalance, SCALERS.get(cfg.scaler), cfg.PCA, params)
                                      .fit(tr[feats].iloc[t], tr[y].iloc[t]), tr[feats].iloc[v]))
              for t, v in folds]
        rows.append({"model": m, "params": json.dumps(params), "CV PR-AUC": np.mean(cv), "CV sd": np.std(cv),
                     "fit s": round(time.time() - t0)})
        show("grid", rows[-1])
    return rows


# Reference rules without learning (score per hour from the error log); thresholds chosen on validation.
# R1 counts errors in the last 24 h. R2 only asks whether there was any: in this dataset 743 of 761 failures
# have an error exactly 24 h before, so R2 shows how far that artefact alone goes.
RULES = {"R1 errors 24h": lambda d: d["error_24h"].to_numpy(dtype=float),
         "R2 any error 24h": lambda d: (d["error_24h"] > 0).to_numpy(dtype=float)}


def rule_rows(va, te, y, h):
    """Test metrics of each reference rule at horizon h (Brier left empty: rule scores are not probabilities)."""
    rows = []
    for name, rule in RULES.items():
        thr = best_threshold(va[y], rule(va))
        p = rule(te)
        ev_recall, lead = event_metrics(te, p, thr, h)
        rows.append({"H": h, "model": name, "imbalance": "-", "CV PR-AUC": np.nan, "CV sd": np.nan, "threshold": thr,
                     **scores(te[y].values, p, thr), "Brier": np.nan, "event recall": ev_recall, "median lead h": lead})
        show("B", rows[-1])
    return rows


def stage_b(df, feats, best, tb):
    """All horizons: grid search by CV, fit + calibrate the best configuration, score on test, choose the model."""
    out, grid_rows, preds, chosen = [], [], {}, {}
    for h in HORIZONS:
        tr, va, te = split(df, h)
        y, folds = f"y_{h}", time_folds(tr, h)
        candidates = {}
        for m, cfg in best.iterrows():
            g = grid_search(m, cfg, tr, feats, y, folds)
            grid_rows += [{"H": h, **r} for r in g]
            top = max(g, key=lambda r: r["CV PR-AUC"])
            params = json.loads(top["params"])
            _, pv, p_tb, method, cbrier = fit_calibrated(m, cfg, params, feats, tr, va, tb, y)
            thr = best_threshold(va[y], pv)
            p = p_tb.loc[te.index].to_numpy()
            ev_recall, lead = event_metrics(te, p, thr, h)
            out.append({"H": h, "model": m, "imbalance": cfg.imbalance, "scaler": cfg.scaler, "params": top["params"],
                        "CV PR-AUC": top["CV PR-AUC"], "CV sd": top["CV sd"], "calibration": method,
                        "val Brier platt": cbrier["platt"], "val Brier isotonic": cbrier["isotonic"], "threshold": thr,
                        **scores(te[y].values, p, thr), "ECE": ece(te[y].values, p),
                        "p = 0 (%)": 100 * float((p == 0).mean()), "event recall": ev_recall, "median lead h": lead})
            candidates[m] = (params, p_tb)
            show("B", out[-1])
        out += rule_rows(va, te, y, h)
        b = pd.DataFrame(out)
        m = b.loc[b[b.H == h]["CV PR-AUC"].idxmax(), "model"]   # chosen on train CV, never on test
        chosen[h] = (m, candidates[m][0])
        preds[f"p_{h}"] = candidates[m][1]
    pd.DataFrame(grid_rows).to_csv(RES_E1 / "e1_hyperparameters.csv", index=False)
    b = pd.DataFrame(out)
    b.to_csv(RES_E1 / "e1_stageB_models.csv", index=False)
    print(b.round(4).to_string(index=False))
    return chosen, preds


def stage_c(df, feats, best, tb, chosen, preds):
    """Per-component probabilities with the model chosen for each horizon; hyperparameters searched per component."""
    rows, grid_rows = [], []
    for h in HORIZONS:
        tr, va, te = split(df, h)
        m, folds = chosen[h][0], time_folds(tr, h)
        for c in COMPS:
            y = f"y_{h}_{c}"
            g = grid_search(m, best.loc[m], tr, feats, y, folds)
            grid_rows += [{"H": h, "component": c, **r} for r in g]
            top = max(g, key=lambda r: r["CV PR-AUC"])
            params = json.loads(top["params"])
            _, _, p_tb, method, _ = fit_calibrated(m, best.loc[m], params, feats, tr, va, tb, y)
            p = p_tb.loc[te.index].to_numpy()
            rows.append({"H": h, "component": c, "model": m, "params": top["params"], "CV PR-AUC": top["CV PR-AUC"],
                         "calibration": method,
                         "test positives %": 100 * te[y].mean(), "PR-AUC": average_precision_score(te[y], p),
                         "ROC-AUC": roc_auc_score(te[y], p), "Brier": brier_score_loss(te[y], p),
                         "ECE": ece(te[y].values, p)})
            preds[f"p_{h}_{c}"] = p_tb
            show("C", rows[-1])
    pd.DataFrame(grid_rows).to_csv(RES_E1 / "e1_hyperparameters_components.csv", index=False)
    c = pd.DataFrame(rows)
    c.to_csv(RES_E1 / "e1_components.csv", index=False)
    print(c.round(4).to_string(index=False))


def make_coherent(df, tb, chosen, preds):
    """Enforce p_24 <= p_48 <= p_72 (overall and per component) and report the chosen models after it."""
    P = tb[["machineID", "datetime"]].join(pd.DataFrame(preds))
    viol = {"any component": coherent(P, [f"p_{h}" for h in HORIZONS])}
    for c in COMPS:
        viol[c] = coherent(P, [f"p_{h}_{c}" for h in HORIZONS])
    print("rows violating p_24 <= p_48 <= p_72 before the cumulative max:", {k: f"{v:.1%}" for k, v in viol.items()})
    rows = []
    for h in HORIZONS:   # labelled test rows only
        te = split(df, h)[2]
        p = P.loc[te.index, f"p_{h}"].to_numpy()
        rows.append({"H": h, "model": chosen[h][0], "params": json.dumps(chosen[h][1]),
                     "violations before %": 100 * viol["any component"],
                     "PR-AUC": average_precision_score(te[f"y_{h}"], p), "Brier": brier_score_loss(te[f"y_{h}"], p),
                     "ECE": ece(te[f"y_{h}"].values, p)})
    pd.DataFrame(rows).to_csv(RES_E1 / "e1_coherent.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    return P


def main():
    df = pd.read_pickle(FEATURES)
    all_feats = [c for c in df if not c.startswith("y_") and c not in ("machineID", "datetime")]
    tb = df[df.datetime >= VAL_END]          # whole test block: predictions exist even where the label does not
    feats, best = stage_a(df, all_feats)
    chosen, preds = stage_b(df, feats, best, tb)
    stage_c(df, feats, best, tb, chosen, preds)
    P = make_coherent(df, tb, chosen, preds)
    P.to_pickle(PREDICTIONS)
    pd.Series(feats).to_csv(RES_E1 / "selected_features.csv", index=False, header=["feature"])


if __name__ == "__main__":
    main()
