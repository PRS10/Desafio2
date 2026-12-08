"""Build the hourly feature/label table (one row per machine and hour) from the 5 PdM CSV files.

Rules (see Plano_AAUTIA_PLNTDIA.docx):
- features use only observations <= t (decision instant); labels look at (t, t+H].
- y_H = 1 if the machine fails in (t, t+H]; y_H_compk = 1 if component k fails in (t, t+H]
  (multi-label: 42 failures share machine and hour with another one).
- labels are NaN where t+H is past the end of the data; the first 30 h of each machine
  (incomplete windows) are dropped.
- sensor thresholds for "hours since max/min" are computed on the training period only.

Usage: .venv/bin/python src/build_features.py  ->  dataset/processed/features.pkl
"""
import numpy as np
import pandas as pd

from config import COMPS, DATA, ERRORS, FEATURES as OUT, HORIZONS, ROOT, SENSORS, TRAIN_END

X, X3 = 8, 24                      # professor's x h and 3x h windows
H = pd.Timedelta(hours=1)


def read(name):
    return pd.read_csv(DATA / f"PdM_{name}.csv", parse_dates=["datetime"])


def event_stats(base, ev, prefix, windows=(), since=True, start=None):
    """For each (machineID, datetime) row of base: number of events <= t, in (t-w, t] for each w,
    and hours since the last event <= t. Events may lie before base's first hour (e.g. 2014 maint)."""
    ev = ev[["machineID", "datetime"]].sort_values("datetime").copy()
    ev["cum"] = ev.groupby("machineID").cumcount() + 1
    ev["last"] = ev["datetime"]

    def asof(times):
        q = pd.DataFrame({"machineID": base["machineID"].values, "datetime": times.values, "i": np.arange(len(base))})
        r = pd.merge_asof(q.sort_values("datetime"), ev, on="datetime", by="machineID", direction="backward")
        return r.sort_values("i")

    now = asof(base["datetime"])
    cum = now["cum"].fillna(0).to_numpy()
    out = {f"{prefix}_cum": cum}
    for w in windows:
        out[f"{prefix}_{w}h"] = cum - asof(base["datetime"] - w * H)["cum"].fillna(0).to_numpy()
    if since:
        last = now["last"].to_numpy()
        # shortcut: no event yet -> hours since `start` (a censored lower bound); fine because only Jan 2015 is affected
        last = np.where(pd.isna(last), np.datetime64(start), last)
        out[f"{prefix}_hours_since"] = (base["datetime"].to_numpy() - last) / np.timedelta64(1, "h")
    return pd.DataFrame(out, index=base.index)


def future_count(base, ev, h):
    """Events in (t, t+h] = count <= t+h minus count <= t."""
    shifted = base.assign(datetime=base["datetime"] + h * H)
    return event_stats(shifted, ev, "f", since=False)["f_cum"] - event_stats(base, ev, "f", since=False)["f_cum"]


def main():
    tel, err, maint, fail = (read(n) for n in ["telemetry", "errors", "maint", "failures"])
    mach = pd.read_csv(DATA / "PdM_machines.csv")
    tel = tel.sort_values(["machineID", "datetime"]).reset_index(drop=True)
    assert tel.groupby("machineID").size().nunique() == 1, "telemetry must be complete hourly series"
    g = tel.groupby("machineID")
    feats = {}

    # --- sensor window features (row-count windows are hours: series are complete and hourly)
    hour = (tel["datetime"] - tel["datetime"].min()) / H
    for s in SENSORS:
        roll = lambda w, f: getattr(g[s].rolling(w), f)().reset_index(level=0, drop=True)  # noqa: E731
        m8, m24 = roll(X, "mean"), roll(X3, "mean")
        mn8, mx8, sd8 = roll(X, "min"), roll(X, "max"), roll(X, "std")
        feats.update({
            f"{s}_mean_{X}h": m8, f"{s}_mean_{X3}h": m24, f"{s}_mean_diff": m24 - m8,
            f"{s}_min_{X}h": mn8, f"{s}_min_{X3}h": roll(X3, "min"), f"{s}_min_change": mn8 - mn8.groupby(tel["machineID"]).shift(X),
            f"{s}_max_{X}h": mx8, f"{s}_max_{X3}h": roll(X3, "max"), f"{s}_max_change": mx8 - mx8.groupby(tel["machineID"]).shift(X),
            f"{s}_range_{X}h": mx8 - mn8,
            f"{s}_std_{X}h": sd8, f"{s}_std_{X3}h": roll(X3, "std"),
            # "média das médias" / "desvio dos desvios": 24 h mean / std of the 8 h mean / std
            f"{s}_mean_of_means": m8.groupby(tel["machineID"]).rolling(X3).mean().reset_index(level=0, drop=True),
            f"{s}_std_of_stds": sd8.groupby(tel["machineID"]).rolling(X3).std().reset_index(level=0, drop=True),
        })
        # least-squares slope over the last X hours, in units/h: cov(h, y) / var(h)
        hy = (hour * tel[s]).groupby(tel["machineID"]).rolling(X).mean().reset_index(level=0, drop=True)
        hm = hour.groupby(tel["machineID"]).rolling(X).mean().reset_index(level=0, drop=True)
        feats[f"{s}_slope_{X}h"] = (hy - hm * m8) / ((X ** 2 - 1) / 12)
    df = pd.concat([tel[["machineID", "datetime"]], pd.DataFrame(feats)], axis=1)

    # --- hours since sensor above p95 / below p5 (thresholds from the training period only)
    train = tel[tel["datetime"] < TRAIN_END]
    for s in SENSORS:
        hi, lo = train[s].quantile(0.95), train[s].quantile(0.05)
        for tag, mask in [("high", tel[s] > hi), ("low", tel[s] < lo)]:
            df[f"{s}_{tag}_hours_since"] = event_stats(df, tel[mask], "x", start=tel["datetime"].min())["x_hours_since"]

    # --- errors
    e = event_stats(df, err, "error", windows=(X, X3), start=tel["datetime"].min())
    df[[f"error_{X}h", f"error_{X3}h", "error_hours_since"]] = e[[f"error_{X}h", f"error_{X3}h", "error_hours_since"]]
    for k in ERRORS:
        e = event_stats(df, err[err["errorID"] == k], k, windows=(X3,), start=tel["datetime"].min())
        df[[f"{k}_{X3}h", f"{k}_hours_since"]] = e[[f"{k}_{X3}h", f"{k}_hours_since"]]

    # --- failures (past only, <= t)
    f = event_stats(df, fail, "failure", windows=(X, X3), start=tel["datetime"].min())
    df[["failure_8h", "failure_24h", "failure_hours_since", "failure_cum"]] = f[[f"failure_{X}h", f"failure_{X3}h", "failure_hours_since", "failure_cum"]]
    for c in COMPS:
        df[f"{c}_failure_cum"] = event_stats(df, fail[fail["failure"] == c], "x", since=False)["x_cum"]

    # --- maintenance: corrective = same machine/hour/comp as a failure; preventive = the rest
    key = ["datetime", "machineID", "comp"]
    corrective = maint.merge(fail.rename(columns={"failure": "comp"})[key].drop_duplicates(), on=key, how="left", indicator=True)["_merge"] == "both"
    for c in COMPS:
        df[f"{c}_repl_hours_since"] = event_stats(df, maint[maint["comp"] == c], "x", start=maint["datetime"].min())["x_hours_since"]
    df["repl_hours_since_mean"] = df[[f"{c}_repl_hours_since" for c in COMPS]].mean(axis=1)
    df["preventive_30d"] = event_stats(df, maint[~corrective.values], "x", windows=(720,), since=False)["x_720h"]

    # --- machine context
    df = df.merge(mach, on="machineID", how="left")
    df = pd.concat([df, pd.get_dummies(df.pop("model"), dtype=np.int8)], axis=1)

    # --- labels: failure in (t, t+H]; NaN where the future is not observed
    end = tel["datetime"].max()
    for h in HORIZONS:
        observed = df["datetime"] + h * H <= end
        df[f"y_{h}"] = (future_count(df, fail, h) > 0).astype("float32").where(observed)
        for c in COMPS:
            df[f"y_{h}_{c}"] = (future_count(df, fail[fail["failure"] == c], h) > 0).astype("float32").where(observed)

    df = df.dropna(subset=[c for c in feats]).reset_index(drop=True)   # drops first 30 h per machine
    num = df.select_dtypes("float64").columns
    df[num] = df[num].astype("float32")
    check(df, fail, maint)
    OUT.parent.mkdir(exist_ok=True)
    df.to_pickle(OUT)
    print(f"{OUT.relative_to(ROOT)}: {df.shape[0]} rows, {df.shape[1]} cols "
          f"({sum(not c.startswith('y_') for c in df.columns) - 2} features)")
    print("positive rate:", {h: round(float(df[f'y_{h}'].mean()), 4) for h in HORIZONS})


def check(df, fail, maint):
    """Leakage / label self-checks on known events."""
    idx = df.set_index(["machineID", "datetime"])
    for _, r in fail.sample(20, random_state=0).iterrows():
        m, t = r["machineID"], r["datetime"]
        if (m, t - H) not in idx.index:
            continue
        before, at = idx.loc[(m, t - H)], idx.loc[(m, t)]
        assert before["y_24"] == 1 and before[f"y_24_{r['failure']}"] == 1, "failure must be in the label of t-1"
        assert at["failure_hours_since"] == 0 and before["failure_hours_since"] > 0, "failure visible only from t"
        assert at[f"{r['failure']}_repl_hours_since"] == 0, "corrective replacement recorded at failure hour"
    assert df.loc[df["datetime"] > df["datetime"].max() - 24 * H, "y_24"].isna().all()
    assert not df.drop(columns=[c for c in df if c.startswith("y_")]).isna().any().any(), "features must be complete"
    assert df["y_72"].dropna().mean() >= df["y_24"].dropna().mean()


if __name__ == "__main__":
    main()
