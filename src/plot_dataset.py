"""Paper figure: what the dataset looks like for one machine (telemetry, errors, replacements, failures, labels).

Usage: .venv/bin/python src/plot_dataset.py  ->  paper/figures/dataset.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config import COMPS, DATA as D, FIGURES, RES_DATA, USE_TEX  # noqa: E402

MID, T0, T1 = 99, pd.Timestamp("2015-03-01"), pd.Timestamp("2015-04-30")
COLOR = dict(zip(COMPS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))   # fixed categorical order
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 7, 
                     "axes.titlelocation": "left", "axes.titlecolor": INK, "pdf.fonttype": 42,
                     "axes.titleweight": "bold"})
if USE_TEX:   # same font as the LNCS paper
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})


def bold(s):
    return rf"\textbf{{{s}}}" if USE_TEX else s


def window(df):
    return df[(df.machineID == MID) & df.datetime.between(T0, T1)]


tel = window(pd.read_csv(D / "PdM_telemetry.csv", parse_dates=["datetime"]))
err = window(pd.read_csv(D / "PdM_errors.csv", parse_dates=["datetime"]))
mnt = window(pd.read_csv(D / "PdM_maint.csv", parse_dates=["datetime"]))
fail = window(pd.read_csv(D / "PdM_failures.csv", parse_dates=["datetime"]))
lab = window(pd.read_pickle(D / "processed" / "features.pkl")[["machineID", "datetime", "y_24", "y_72"]])
key = ["datetime", "comp"]
corrective = mnt.merge(fail.rename(columns={"failure": "comp"})[key], on=key, how="left", indicator=True)["_merge"].eq("both").values

fig, ax = plt.subplots(4, 1, figsize=(4.8, 3.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.2, 1.1, 0.5], "hspace": 0.55})

# 1. telemetry (one of the four sensors)
a = ax[0]
a.plot(tel.datetime, tel.rotate, color="#c8c8c8", linewidth=0.4)
a.plot(tel.datetime, tel.rotate.rolling(24).mean(), color=COLOR["comp1"], linewidth=1.2)
a.set_title(bold("Telemetry, hourly (rotation shown; also voltage, pressure, vibration)"))
a.annotate("24 h mean", (T1, tel.rotate.rolling(24).mean().iloc[-1]), xytext=(4, 0), textcoords="offset points", color=INK, va="center", fontsize=6)
a.set_ylabel("rpm")

# 2. errors by type
a = ax[1]
types = [f"error{k}" for k in range(1, 6)]
a.scatter(err.datetime, err.errorID.map({t: i for i, t in enumerate(types)}), marker="|", s=40, color=INK, linewidth=1)
a.set_yticks(range(5), types); a.set_ylim(-0.7, 4.7); a.invert_yaxis()
a.set_title(bold("Error events (non-breaking alarms)"))

# 3. components: preventive replacements, failures (with corrective replacement)
a = ax[2]
y = {c: i for i, c in enumerate(COMPS)}
prev = mnt[~corrective]
a.scatter(prev.datetime, prev.comp.map(y), marker="o", s=14, facecolor="white", edgecolor=[COLOR[c] for c in prev.comp], linewidth=1, label="preventive replacement")
a.scatter(fail.datetime, fail.failure.map(y), marker="X", s=30, color=[COLOR[c] for c in fail.failure], edgecolor="white", linewidth=0.5, label="failure + corrective replacement")
a.set_yticks(range(4), COMPS); a.set_ylim(-0.7, 3.7); a.invert_yaxis()
a.set_title(bold("Maintenance and failures by component"))
from matplotlib.lines import Line2D
a.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, label="preventive\nreplacement"),
                  Line2D([], [], marker="X", ls="", color=MUTED, label="failure +\ncorrective\nreplacement")],
         loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=6, handletextpad=0.2, labelspacing=0.8)
for f in fail.itertuples():   # failures as faint guides across all lanes
    for b in ax[:2]:
        b.axvline(f.datetime, color=COLOR[f.failure], linewidth=0.8, linestyle=(0, (2, 2)), zorder=0)

# 4. labels
a = ax[3]
a.fill_between(lab.datetime, 0, lab.y_72, step="post", color="#9dc8f7", linewidth=0, label=r"$y_{72}$")
a.fill_between(lab.datetime, 0, lab.y_24, step="post", color=COLOR["comp1"], linewidth=0, label=r"$y_{24}$")
a.set_yticks([]); a.set_ylim(0, 1.05)
a.set_title(bold(r"Labels: failure within $(t, t+H]$"))
a.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=6, handlelength=1)

for a in ax:
    a.grid(axis="x", color=GRID, linewidth=0.5); a.tick_params(length=2)
    a.spines["left"].set_visible(a is not ax[3])
ax[3].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
fig.savefig(FIGURES / "dataset.pdf", bbox_inches="tight")
fig.savefig(RES_DATA / "dataset_preview.png", dpi=180, bbox_inches="tight")
