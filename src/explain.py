"""SHAP explanations (plan section 4.4) for the model chosen per horizon in E1 (best train-CV PR-AUC).

Global: mean |SHAP| ranking + beeswarm per horizon on a balanced test sample.
Local: top factors behind the highest-risk machines at one test instant (what a technician would read).
SHAP is computed on the uncalibrated model; isotonic calibration is monotone, so the ranking of
factors is unchanged, but values are in the model's own output scale (log-odds or probability).

Usage: .venv/bin/python src/explain.py [N_PER_CLASS]  ->  results/shap_*.csv, results/shap_beeswarm_*.png
"""
import json
import sys
import time

import matplotlib
from config import USE_TEX
matplotlib.use("Agg")
if USE_TEX:   # same font as the LNCS paper
    matplotlib.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from config import FEATURES, RES_E1, RES_SHAP, SEED  # noqa: E402
from modelling import SCALERS, make, score, split  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500   # test rows per class for the global plots


def shap_values(model, X):
    """TreeSHAP in parallel chunks; returns the positive-class attributions (n, f)."""
    explainer = shap.TreeExplainer(model)
    parts = Parallel(n_jobs=-1)(delayed(explainer.shap_values)(c) for c in np.array_split(X, min(14, len(X))))
    v = np.concatenate([p[1] if isinstance(p, list) else p for p in parts])
    return v[..., 1] if v.ndim == 3 else v


def top_factors(row_shap, row_x, k=3):
    idx = np.argsort(-row_shap)[:k]   # factors that push the risk up
    return "; ".join(f"{row_x.index[i]}={row_x.iloc[i]:.0f} (+{row_shap[i]:.2f})" for i in idx)


def main():
    df = pd.read_pickle(FEATURES)
    feats = pd.read_csv(RES_E1 / "selected_features.csv")["feature"].tolist()
    e1 = pd.read_csv(RES_E1 / "e1_stageB_models.csv")
    chosen = e1.loc[e1.groupby("H")["CV PR-AUC"].idxmax()]
    glob, local = {}, []
    for _, c in chosen.iterrows():
        h, y = int(c.H), f"y_{int(c.H)}"
        tr, va, te = split(df, h)
        params = json.loads(c.params)   # hyperparameters chosen by the grid search in train.py
        model = make(c.model, c.imbalance, SCALERS.get(c.scaler), params=params).fit(tr[feats], tr[y])["model"]
        sample = pd.concat([te[te[y] == k].sample(min(N, int((te[y] == k).sum())), random_state=SEED) for k in (0, 1)])
        t0 = time.time()
        sv = shap_values(model, sample[feats])
        print(f"H={h} {c.model}: SHAP on {len(sample)} rows in {time.time() - t0:.0f}s")
        glob[f"{h}h ({c.model})"] = pd.Series(np.abs(sv).mean(0), feats)
        names = [f.replace("_", r"\_") for f in feats] if USE_TEX else feats   # "_" is special in LaTeX
        shap.summary_plot(sv, sample[feats], feature_names=names, max_display=12, show=False, plot_size=(4.4, 3.2))
        plt.title(f"SHAP, failure within {h} h ({c.model})", fontsize=9)
        for ax in plt.gcf().axes:   # shap hard-codes 13 pt labels; match the paper's 9 pt captions
            ax.tick_params(labelsize=8)
            ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
        for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
            plt.savefig(RES_SHAP / f"shap_beeswarm_{h}h.{ext}", bbox_inches="tight", **kw)
        plt.close()

        # local: the 5 riskiest machines at the first test hour of 1 December
        t = pd.Timestamp("2015-12-01 06:00")
        now = te[te.datetime == t]
        risk = score(model, now[feats])        # log-odds / margin: no ties from saturation
        top = now.iloc[np.argsort(-risk)[:5]]
        tv = shap_values(model, top[feats])
        for (i, r), s, p in zip(top.iterrows(), tv, np.sort(risk)[::-1][:5]):
            local.append({"H": h, "datetime": t, "machineID": r.machineID, "score (log-odds)": round(float(p), 2),
                          "failed within H": int(r[y]), "top factors": top_factors(s, r[feats])})
    g = pd.DataFrame(glob)
    g = g.loc[g.max(axis=1).sort_values(ascending=False).index]
    g.to_csv(RES_SHAP / "shap_global.csv")
    pd.DataFrame(local).to_csv(RES_SHAP / "shap_local_example.csv", index=False)
    print((g / g.sum()).head(12).round(3).to_string())
    print(pd.DataFrame(local).to_string(index=False))


if __name__ == "__main__":
    main()
