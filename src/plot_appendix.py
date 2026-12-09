"""Appendix figures of the paper (run after ablation.py and explain.py).

A.6 why 48 h: sensor shift and sensors-only alert rate by hours before a failure
    (results/e1b_cenarios/e1b_sensor_signal_by_time_to_failure.csv, ablation.py part D), in English and Portuguese.
A.7 SHAP beeswarm of the 48 h model, copied from results/shap/.
Usage: .venv/bin/python src/plot_appendix.py  ->  paper/figures/horizon_{en,pt}.pdf, shap_48h.pdf
"""
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config import FIGURES, RES_E1B, RES_SHAP, USE_TEX  # noqa: E402

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 7, "axes.titlelocation": "left",
                     "axes.titlecolor": INK, "axes.titleweight": "bold", "pdf.fonttype": 42})
if USE_TEX:   # same font as the LNCS paper
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})

TEXT = {
    "en": {"shift": "(a) Shift of the 24 h sensor means", "shift_y": "standard deviations",
           "alert": "(b) Sensors-only 72 h model", "alert_y": "hours with an alert (\\%)",
           "x": "hours before the failure", "bg": "far from any failure", "h48": "48 h"},
    "pt": {"shift": "(a) Afastamento das médias de 24 h", "shift_y": "desvios-padrão",
           "alert": "(b) Modelo de 72 h só com sensores", "alert_y": "horas com alerta (\\%)",
           "x": "horas antes da avaria", "bg": "longe de qualquer avaria", "h48": "48 h"},
}

d = pd.read_csv(RES_E1B / "e1b_sensor_signal_by_time_to_failure.csv")
background = 100 * d.loc[d.bin.str.startswith(">"), "sensors-only alert rate (test)"].iloc[0]
d = d[~d.bin.str.startswith(">")].copy()
d["mid"] = d.bin.str.extract(r"\((\d+),").astype(int)[0] + 6          # bin centre, 12 h bins
d["alert"] = 100 * d["sensors-only alert rate (test)"]

for lang, t in TEXT.items():
    if not USE_TEX:
        t = {k: v.replace("\\%", "%") for k, v in t.items()}
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 1.8), sharex=True, gridspec_kw={"wspace": 0.35})
    for a, col, title, ylab in ((ax[0], "max |shift|", t["shift"], t["shift_y"]),
                                (ax[1], "alert", t["alert"], t["alert_y"])):
        a.axvline(48, color=MUTED, linestyle=":", linewidth=0.8)
        a.plot(d.mid, d[col], color=BLUE, linewidth=1.5, marker="o", markersize=3)
        a.set_title(title)
        a.set_ylabel(ylab)
        a.set_xlabel(t["x"])
        a.set_xticks([0, 24, 48, 72, 96, 120, 144, 168])
        a.grid(axis="y", color=GRID, linewidth=0.5)
        a.set_axisbelow(True)
        a.text(50, a.get_ylim()[1] * 0.92, t["h48"], color=MUTED, fontsize=6)
    ax[1].axhline(background, color=MUTED, linestyle="--", linewidth=0.8)
    ax[1].text(62, background + 4, t["bg"], color=MUTED, fontsize=6)
    ax[1].set_ylim(0, 100)
    fig.savefig(FIGURES / f"horizon_{lang}.pdf", bbox_inches="tight")
    plt.close(fig)
shutil.copy(RES_SHAP / "shap_beeswarm_48h.pdf", FIGURES / "shap_48h.pdf")
print("saved", [f"horizon_{lang}.pdf" for lang in TEXT] + ["shap_48h.pdf"])
