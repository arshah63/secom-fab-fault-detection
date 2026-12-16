"""Statistical process control (SPC) on SECOM.

Run from src/:   python spc.py --data ../data --out ../results/spc

Charts
  1. p-chart: daily fail fraction (attribute SPC), limits from the training period.
  2. Individuals charts for key sensors, with Western Electric rules 1-4.
     Phase I: limits come from training-period PASS runs, trimmed iteratively of points beyond 3 sigma.
     Two sigma estimates are compared: short-term (MR-bar / 1.128, the textbook choice for individuals)
     and long-term (sample SD). SECOM sensors are strongly autocorrelated (plateaus, level shifts), so
     short-term limits alarm on a large share of normal runs; plots use long-term limits.
  3. EWMA (lambda = 0.2, L = 3) and two-sided tabular CUSUM (k = 0.5 sigma, h = 5 sigma) charts, which
     catch small sustained shifts faster than 3-sigma limits.
  4. Do alarms matter? Fail rate in alarmed vs non-alarmed runs, per chart.
Not included: Cpk/Ppk. Capability needs specification limits, and SECOM sensors are anonymized with
no specs, so any capability index would be invented.
Multivariate SPC (PCA Hotelling T^2 / SPE) lives in phase3.py.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_secom, time_split

D2 = 1.128          # d2 constant for moving ranges of 2
DEFAULT_SENSORS = ["s059", "s247", "s033", "s129", "s460", "s031"]


# ------------------------------------------------------------------ limits
def phase1_limits(x, max_iter=10):
    """Center line plus two sigma estimates from baseline data (points beyond 3 sigma dropped until stable).

    short-term sigma = MR-bar / d2  (textbook for individuals charts; assumes consecutive runs independent)
    long-term sigma  = sample SD    (includes slow wander and level shifts)
    A long/short ratio well above 1 means the sensor is autocorrelated or drifting, and short-term
    limits will alarm far more often than the nominal 0.27%.
    """
    x = pd.Series(x).dropna().values
    for _ in range(max_iter):
        center, sd = x.mean(), x.std(ddof=1)
        keep = np.abs(x - center) <= 3 * sd
        if keep.all() or keep.sum() < 20:
            break
        x = x[keep]
    sigma_st = np.mean(np.abs(np.diff(x))) / D2
    return float(x.mean()), float(sigma_st), float(x.std(ddof=1)), len(x)


def western_electric(x, center, sigma):
    """Flag points that break Western Electric rules 1-4 (NaN readings never alarm)."""
    z = (np.asarray(x, float) - center) / sigma
    n = len(z)
    flags = {f"rule{i}": np.zeros(n, bool) for i in (1, 2, 3, 4)}
    flags["rule1"] = np.abs(z) > 3                                     # 1 point beyond 3 sigma
    for i in range(n):
        w3, w5, w8 = z[max(0, i - 2):i + 1], z[max(0, i - 4):i + 1], z[max(0, i - 7):i + 1]
        if len(w3) == 3 and ((w3 > 2).sum() >= 2 or (w3 < -2).sum() >= 2):
            flags["rule2"][i] = True                                   # 2 of 3 beyond 2 sigma, same side
        if len(w5) == 5 and ((w5 > 1).sum() >= 4 or (w5 < -1).sum() >= 4):
            flags["rule3"][i] = True                                   # 4 of 5 beyond 1 sigma, same side
        if len(w8) == 8 and ((w8 > 0).all() or (w8 < 0).all()):
            flags["rule4"][i] = True                                   # 8 in a row on one side
    flags["any"] = flags["rule1"] | flags["rule2"] | flags["rule3"] | flags["rule4"]
    return flags


def ewma(x, center, sigma, lam=0.2, L=3.0):
    x = pd.Series(x).fillna(center).values
    z = np.empty(len(x)); prev = center
    for i, v in enumerate(x):
        prev = lam * v + (1 - lam) * prev; z[i] = prev
    i = np.arange(1, len(x) + 1)
    width = L * sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * i)))
    return z, center + width, center - width


def cusum(x, center, sigma, k=0.5, h=5.0):
    """Two-sided tabular CUSUM, reset to 0 after each signal so later shifts can be detected too.

    Returns the upper/lower sums, the decision limit h, and the indices where a signal fired.
    """
    x = (pd.Series(x).fillna(center).values - center) / sigma
    hi, lo = np.zeros(len(x)), np.zeros(len(x))
    signals, ph, pl = [], 0.0, 0.0
    for i in range(len(x)):
        ph, pl = max(0, ph + x[i] - k), max(0, pl - x[i] - k)
        hi[i], lo[i] = ph, pl
        if ph > h or pl > h:
            signals.append(i)
            ph, pl = 0.0, 0.0
    return hi, lo, h, np.array(signals, int)


def fail_rates(alarm, y):
    """Fail rate among alarmed vs non-alarmed runs (None where a group is empty)."""
    alarm, y = np.asarray(alarm, bool), np.asarray(y)
    rate = lambda m: round(float(y[m].mean()), 3) if m.sum() else None
    return {"fail_rate_alarmed": rate(alarm), "fail_rate_not_alarmed": rate(~alarm),
            "fails_alarmed": f"{int(y[alarm].sum())}/{int(y.sum())}"}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results/spc")
    ap.add_argument("--sensors", nargs="*", default=DEFAULT_SENSORS)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    X, y, t = load_secom(args.data)
    X_tr, X_te, y_tr, y_te, t_tr, t_te = time_split(X, y, t, test_frac=0.3)
    n_tr, cut_time = len(X_tr), t_te.iloc[0]
    R = {}

    # ---------------- 1. p-chart of daily fail fraction
    day = t.dt.floor("D")
    daily = pd.DataFrame({"n": y.groupby(day).size(), "fails": y.groupby(day).sum()})
    daily = daily[daily["n"] >= 3]
    daily["p"] = daily["fails"] / daily["n"]
    train_days = daily.index < cut_time.floor("D")
    pbar = daily.loc[train_days, "fails"].sum() / daily.loc[train_days, "n"].sum()
    daily["ucl"] = pbar + 3 * np.sqrt(pbar * (1 - pbar) / daily["n"])
    daily["lcl"] = (pbar - 3 * np.sqrt(pbar * (1 - pbar) / daily["n"])).clip(lower=0)
    daily["ooc_high"], daily["ooc_low"] = daily["p"] > daily["ucl"], daily["p"] < daily["lcl"]
    R["p_chart"] = {
        "days": int(len(daily)), "pbar_training_period": round(float(pbar), 4),
        "days_above_ucl": [str(d.date()) for d in daily.index[daily["ooc_high"]]],
        "days_below_lcl": int(daily["ooc_low"].sum()),
        "note": "Days with fewer than 3 runs are dropped; limits vary with daily run count.",
    }
    print(f"[1] p-chart: p-bar {pbar:.3f}; {len(R['p_chart']['days_above_ucl'])} of {len(daily)} days above UCL: "
          f"{', '.join(R['p_chart']['days_above_ucl'])}")

    # ---------------- 2-4. sensor charts
    R["sensors"] = {}
    fig, axes = plt.subplots(len(args.sensors), 3, figsize=(16, 2.6 * len(args.sensors)), sharex=True)
    for row, s in enumerate(args.sensors):
        base = X_tr.loc[y_tr.values == 0, s]
        center, sig_st, sig_lt, n_base = phase1_limits(base)
        x = X[s].values
        valid = ~np.isnan(x)
        info = {"center": round(center, 4), "sigma_short_term_MRbar": round(sig_st, 4),
                "sigma_long_term_SD": round(sig_lt, 4), "long_to_short_ratio": round(sig_lt / sig_st, 2),
                "phase1_points": n_base}
        for label, sigma in [("short_term", sig_st), ("long_term", sig_lt)]:
            we = western_electric(x, center, sigma)
            z, e_hi, e_lo = ewma(x, center, sigma)
            c_hi, c_lo, h, c_sig = cusum(x, center, sigma)
            c_flag = np.zeros(len(x), bool); c_flag[c_sig] = True
            charts = {"rule1_3sigma": we["rule1"], "western_electric_any": we["any"],
                      "ewma": ((z > e_hi) | (z < e_lo)) & valid, "cusum_signal": c_flag & valid}
            info[label] = {"cusum_signals": int(len(c_sig)),
                           "cusum_signal_dates_first10": [str(t.iloc[i]) for i in c_sig[:10]]}
            for name, alarm in charts.items():
                info[label][name] = {
                    "alarm_rate_train_passes": round(float(alarm[:n_tr][y_tr.values == 0].mean()), 3),
                    "alarm_rate_test_passes": round(float(alarm[n_tr:][y_te.values == 0].mean()), 3),
                    "train": fail_rates(alarm[:n_tr], y_tr), "test": fail_rates(alarm[n_tr:], y_te)}
            if label == "long_term":   # charts below use long-term limits
                plot_we, plot_z, plot_ehi, plot_elo, plot_chi, plot_clo = we, z, e_hi, e_lo, c_hi, c_lo
                e_alarm, c_alarm, c_sig_plot = charts["ewma"], charts["cusum_signal"], c_sig
        R["sensors"][s] = info
        st, lt = info["short_term"], info["long_term"]
        print(f"[2-4] {s}: σLT/σST {info['long_to_short_ratio']:.1f} | 3σ alarms on train passes: short-term "
              f"{st['rule1_3sigma']['alarm_rate_train_passes']:.0%}, long-term {lt['rule1_3sigma']['alarm_rate_train_passes']:.0%}"
              f" | long-term EWMA test: passes alarmed {lt['ewma']['alarm_rate_test_passes']:.0%}, fail rate alarmed/not "
              f"{lt['ewma']['test']['fail_rate_alarmed']}/{lt['ewma']['test']['fail_rate_not_alarmed']}")
        we, z, e_hi, e_lo, c_hi, c_lo = plot_we, plot_z, plot_ehi, plot_elo, plot_chi, plot_clo
        sigma = sig_lt

        # plots: I chart, EWMA, CUSUM
        a = axes[row, 0]
        a.scatter(t[~we["any"]], x[~we["any"]], s=3, c="gray", alpha=0.5)
        a.scatter(t[we["any"]], x[we["any"]], s=6, c="orange", label="Western Electric alarm")
        a.scatter(t[y == 1], x[y.values == 1], s=12, facecolors="none", edgecolors="red", label="fail")
        for v, ls in [(center, "-"), (center + 3 * sigma, "--"), (center - 3 * sigma, "--")]:
            a.axhline(v, c="green", ls=ls, lw=1)
        for v in (center + 3 * sig_st, center - 3 * sig_st):
            a.axhline(v, c="purple", ls=":", lw=1)
        a.set_ylabel(s)
        a = axes[row, 1]
        a.plot(t, z, lw=0.8); a.plot(t, e_hi, "g--", lw=0.8); a.plot(t, e_lo, "g--", lw=0.8)
        a.scatter(t[e_alarm], z[e_alarm], s=4, c="orange")
        a = axes[row, 2]
        a.plot(t, c_hi, lw=0.8, label="CUSUM+"); a.plot(t, c_lo, lw=0.8, label="CUSUM−")
        a.scatter(t.iloc[c_sig_plot], np.full(len(c_sig_plot), h), marker="v", s=12, c="red", label="signal (then reset)")
        a.axhline(h, c="green", ls="--", lw=1)
        for a in axes[row]:
            a.axvline(cut_time, c="blue", ls=":", lw=1)
    axes[0, 0].set_title("Individuals chart: green = long-term 3σ, purple = short-term (MR) 3σ")
    axes[0, 1].set_title("EWMA (λ=0.2, L=3, long-term σ)"); axes[0, 2].set_title("CUSUM (k=0.5σ, h=5σ, long-term σ, reset after signal)")
    axes[0, 0].legend(fontsize=7, loc="upper right"); axes[0, 2].legend(fontsize=7)
    for a in axes[-1]:
        a.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(out / "sensor_control_charts.png", dpi=130)

    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(daily.index, daily["p"], marker="o", ms=3, lw=1, label="daily fail fraction")
    ax.step(daily.index, daily["ucl"], where="mid", c="green", ls="--", lw=1, label="UCL / LCL")
    ax.step(daily.index, daily["lcl"], where="mid", c="green", ls="--", lw=1)
    ax.axhline(pbar, c="green", lw=1, label=f"p̄ = {pbar:.3f} (training period)")
    ax.scatter(daily.index[daily["ooc_high"]], daily["p"][daily["ooc_high"]], c="red", zorder=3, label="above UCL")
    ax.axvline(cut_time, c="blue", ls=":", lw=1, label="train | test")
    ax.set_ylabel("Fail fraction"); ax.set_title("p-chart: daily fail fraction"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "p_chart.png", dpi=150)

    (out / "spc_results.json").write_text(json.dumps(R, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
