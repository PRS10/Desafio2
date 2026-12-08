"""Experiment E1b: which inputs matter, and up to which horizon is prediction useful.

A. Scenarios by feature family (all / without one family / only sensors / only errors), H = 24/48/72 h.
B. Feature relevance: permutation importance on validation, then refit with the top-k features and
   with the features that never help removed, to check whether the result is the same.
C. Horizon: PR-AUC for H = 24..168 h, and the alert rate of the 72 h model as a function of the
   hours left until the failure (when does the warning signal appear?).
D. Same question without the label effect: model-free shift of each sensor's 24 h mean by hours left to
   the failure (training block), and the alert rate of a sensors-only 72 h model.
E. Right part: share of test failures whose most likely component (from train.py's calibrated
   per-component predictions) is the one that failed, 24-47 h before the failure; before ~T-24 h the
   matching error is not yet logged, so this checks the identification without the error artefact.

All parts use LightGBM + SMOTE (the best Stage A configuration, default hyperparameters, so scenarios are
compared with one fixed model) on the selected features, trained on the training block only. Every choice (threshold, ranking, k) is made on validation; test is reported.
Usage: .venv/bin/python src/ablation.py [A|B|C|D|E ...]   (E only needs train.py's predictions)  ->  results/e1b_*.csv
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import COMPS, DATA, FEATURES, HORIZONS, PREDICTIONS, RES_E1, RES_E1B, SEED, SENSORS, VAL_END
from evaluation import best_threshold, event_metrics
from modelling import make, score, split

FAMILIES = {
    "sensor windows": lambda c: c.split("_")[0] in SENSORS and "hours_since" not in c,
    "sensor extremes": lambda c: c.split("_")[0] in SENSORS and "hours_since" in c,
    "errors": lambda c: c.startswith("error"),
    "past failures": lambda c: "failure" in c,
    "maintenance": lambda c: "repl" in c or "preventive" in c,
    "machine": lambda c: c == "age" or c.startswith("model"),
}


def family(c):
    return next(k for k, f in FAMILIES.items() if f(c))


def fit_eval(df, h, feats):
    """Fit on train, threshold on validation; PR-AUC on val/test and event metrics on test."""
    tr, va, te = split(df, h)
    y = f"y_{h}"
    t0 = time.time()
    model = make("LightGBM", "smote").fit(tr[feats], tr[y])
    pv, pt = score(model, va[feats]), score(model, te[feats])
    thr = best_threshold(va[y], pv)
    ev, lead = event_metrics(te, pt, thr, h)
    return model, {"H": h, "n features": len(feats), "val PR-AUC": average_precision_score(va[y], pv),
                   "test PR-AUC": average_precision_score(te[y], pt), "test positives %": 100 * te[y].mean(),
                   "event recall": ev, "median lead h": lead, "fit s": round(time.time() - t0)}


def part_a(df, feats):
    fam = {k: [c for c in feats if family(c) == k] for k in FAMILIES}
    scen = {"all": feats}
    scen.update({f"without {k}": [c for c in feats if family(c) != k] for k in FAMILIES})
    scen["only sensors"] = fam["sensor windows"] + fam["sensor extremes"]
    scen["only errors"] = fam["errors"]
    rows = []
    for h in HORIZONS:
        for name, cols in scen.items():
            rows.append({"scenario": name, **fit_eval(df, h, cols)[1]})
            print("  A", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES_E1B / "e1b_scenarios.csv", index=False)
    print(out.pivot(index="scenario", columns="H", values="test PR-AUC").loc[list(scen)].round(3).to_string())


def permutation_importance(model, va, feats, y, rng):
    """Drop in validation PR-AUC when one column is shuffled (all positives + 30k negatives, 2 repeats)."""
    pos, neg = va[va[y] == 1], va[va[y] == 0]
    s = pd.concat([pos, neg.sample(min(30_000, len(neg)), random_state=SEED)])
    X, yy = s[feats].copy(), s[y].to_numpy()
    base = average_precision_score(yy, score(model, X))
    imp = {}
    for c in feats:
        drops = []
        for _ in range(2):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            drops.append(base - average_precision_score(yy, score(model, Xp)))
        imp[c] = float(np.mean(drops))
    return pd.Series(imp)


def part_b(df, feats):
    rng = np.random.default_rng(SEED)
    imps, rows = {}, []
    for h in HORIZONS:
        tr, va, _ = split(df, h)
        model, r = fit_eval(df, h, feats)
        rows.append({"subset": "all", **r})
        t0 = time.time()
        imps[h] = permutation_importance(model, va, feats, f"y_{h}", rng)
        print(f"  B H={h}: permutation importance in {time.time() - t0:.0f}s; "
              f"{int((imps[h] <= 0).sum())} features with no positive effect", flush=True)
        order = imps[h].sort_values(ascending=False).index.tolist()
        for k in (5, 10, 20, 40, 60):
            rows.append({"subset": f"top {k}", **fit_eval(df, h, order[:k])[1]})
            print("  B", {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in rows[-1].items()}, flush=True)
    imp = pd.DataFrame(imps).add_prefix("H")
    imp["family"] = [family(c) for c in imp.index]
    useless = imp.index[(imp[[f"H{h}" for h in HORIZONS]] <= 0).all(axis=1)].tolist()
    print(f"  B features with no positive effect at any horizon ({len(useless)}): {useless}")
    for h in HORIZONS:   # refit without them: is the result the same?
        rows.append({"subset": f"without {len(useless)} never-useful", **fit_eval(df, h, [c for c in feats if c not in useless])[1]})
        print("  B", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    imp.sort_values(f"H{HORIZONS[-1]}", ascending=False).to_csv(RES_E1B / "e1b_permutation_importance.csv")
    out = pd.DataFrame(rows)
    out.to_csv(RES_E1B / "e1b_feature_subsets.csv", index=False)
    print(out.pivot(index="subset", columns="H", values="test PR-AUC").round(3).to_string())


def hours_to_failure(df):
    """Hours from t to the next failure strictly after t (NaN if none)."""
    fail = pd.read_csv(DATA / "PdM_failures.csv", parse_dates=["datetime"])[["machineID", "datetime"]].drop_duplicates()
    fail = fail.sort_values("datetime").assign(next_fail=lambda d: d["datetime"])
    q = df[["machineID", "datetime"]].reset_index().sort_values("datetime")
    r = pd.merge_asof(q, fail, on="datetime", by="machineID", direction="forward", allow_exact_matches=False)
    r = r.set_index("index").sort_index()
    return (r["next_fail"] - r["datetime"]) / pd.Timedelta(hours=1)


def part_c(df, feats):
    ttf = hours_to_failure(df)
    end = df["datetime"].max()
    for h in (24, 48, 72, 96, 120, 168):
        lab = (ttf <= h).astype("float32").where(df["datetime"] + pd.Timedelta(hours=h) <= end)
        if f"y_{h}" in df:   # the definition must match build_features.py
            assert lab.fillna(-1).equals(df[f"y_{h}"].fillna(-1)), "hours_to_failure disagrees with y_H"
        df[f"y_{h}"] = lab
    rows, model72 = [], None
    for h in (24, 48, 72, 96, 120, 168):
        model, r = fit_eval(df, h, feats)
        rows.append(r)
        print("  C", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        if h == 72:
            model72 = model
    out = pd.DataFrame(rows)
    out["PR-AUC / positive rate"] = out["test PR-AUC"] / (out["test positives %"] / 100)
    out.to_csv(RES_E1B / "e1b_horizons.csv", index=False)

    # when does the warning appear? alert rate of the 72 h model on test rows, by hours left to the failure
    _, va, te = split(df, 72)
    thr = best_threshold(va["y_72"], score(model72, va[feats]))
    te = te.assign(ttf=ttf.loc[te.index], p=score(model72, te[feats]))
    bins = list(range(0, 169, 12))
    near = te[te.ttf <= 168].assign(bin=lambda d: pd.cut(d.ttf, bins, right=True))
    far = te[te.ttf.isna() | (te.ttf > 168)]
    det = near.groupby("bin", observed=True).agg(rows=("p", "size"), alert_rate=("p", lambda p: (p >= thr).mean()),
                                                 median_score=("p", "median"))
    det.index = [f"({iv.left}, {iv.right}] h" for iv in det.index]
    det.loc["> 168 h or none"] = [len(far), (far.p >= thr).mean(), far.p.median()]
    det.to_csv(RES_E1B / "e1b_alert_by_time_to_failure.csv")
    print(out.round(3).to_string(index=False))
    print(det.round(3).to_string())


def part_d(df, feats):
    ttf = hours_to_failure(df)
    bins = list(range(0, 169, 12))
    label = lambda iv: f"({iv.left}, {iv.right}] h"   # noqa: E731
    tr, va, te = split(df, 72)
    # 1) model-free: standardised shift of the sensor 24 h means (vs. rows > 168 h from any failure), train block
    d = tr.assign(ttf=ttf.loc[tr.index])
    far = d[d.ttf.isna() | (d.ttf > 168)]
    near = d[d.ttf <= 168].assign(bin=lambda x: pd.cut(x.ttf, bins).map(label))
    shift = pd.DataFrame({s: (near.groupby("bin", sort=False)[f"{s}_mean_24h"].mean() - far[f"{s}_mean_24h"].mean())
                          / far[f"{s}_mean_24h"].std() for s in SENSORS})
    shift["max |shift|"] = shift.abs().max(axis=1)
    # 2) sensors-only 72 h model: alert rate by hours left (threshold on validation)
    sens = [c for c in feats if family(c) in ("sensor windows", "sensor extremes")]
    model = make("LightGBM", "smote").fit(tr[sens], tr["y_72"])
    thr = best_threshold(va["y_72"], score(model, va[sens]))
    t = te.assign(ttf=ttf.loc[te.index], p=score(model, te[sens]))
    near_t = t[t.ttf <= 168].assign(bin=lambda x: pd.cut(x.ttf, bins).map(label))
    shift["sensors-only alert rate (test)"] = near_t.groupby("bin", sort=False).p.apply(lambda p: (p >= thr).mean())
    shift = shift.reindex([f"({lo}, {lo + 12}] h" for lo in bins[:-1]])
    shift.loc["> 168 h or none", "sensors-only alert rate (test)"] = (t.loc[t.ttf.isna() | (t.ttf > 168), "p"] >= thr).mean()
    shift.to_csv(RES_E1B / "e1b_sensor_signal_by_time_to_failure.csv")
    print(shift.round(3).to_string())


def part_e(df=None, feats=None):
    P = pd.read_pickle(PREDICTIONS).set_index(["machineID", "datetime"])
    fail = pd.read_csv(DATA / "PdM_failures.csv", parse_dates=["datetime"])
    rows = []
    for lead in (24, 30, 36, 42, 47):
        ev = fail[fail.datetime >= VAL_END + pd.Timedelta(hours=lead)].groupby(["machineID", "datetime"])["failure"].apply(set)
        for h in HORIZONS:
            if lead >= h:
                continue
            cols = [f"p_{h}_{c}" for c in COMPS]
            hits = [COMPS[int(np.argmax(P.loc[(m, T - pd.Timedelta(hours=lead)), cols].to_numpy()))] in parts
                    for (m, T), parts in ev.items() if (m, T - pd.Timedelta(hours=lead)) in P.index]
            rows.append({"hours before failure": lead, "H": h, "failures": len(hits), "right part %": 100 * float(np.mean(hits))})
    out = pd.DataFrame(rows)
    out.to_csv(RES_E1B / "e1b_right_part_by_lead.csv", index=False)
    print(out.pivot(index="hours before failure", columns="H", values="right part %").round(1).to_string())


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C", "D", "E"]
    needs_data = set(parts) - {"E"}
    df = pd.read_pickle(FEATURES) if needs_data else None
    feats = pd.read_csv(RES_E1 / "selected_features.csv")["feature"].tolist() if needs_data else None
    for p in parts:
        print(f"--- part {p}", flush=True)
        {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e}[p](df, feats)
