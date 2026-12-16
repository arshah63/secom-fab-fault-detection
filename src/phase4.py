"""Phase 4: turn scores into decisions with a cost-based alarm threshold.

Run from src/:   python phase4.py --data ../data --out ../results/phase4

Cost model (per run, in units of one inspection)
  * every flagged run is inspected: cost 1 (pass or fail)
  * every fail that is NOT flagged escapes: cost R  (R = cost ratio, swept from 1 to 100)
  * a flagged fail is caught by the inspection, so it costs only the inspection
SECOM has no real cost data, so R is a scenario knob, not a measured number.

Policies compared on the test period (latest 30% of runs)
  * inspect nothing / inspect everything (the trivial baselines; the cheaper one is the bar to beat)
  * tuned LightGBM (Phase 2 settings) with its threshold chosen on TRAINING out-of-fold scores
    (4-fold expanding-window CV), never on the test period
  * the same model with the threshold that would have been best on the test period: an oracle,
    shown only to measure how much the threshold choice itself costs (not deployable)
  * the same model, flagging the top q% of runs relative to the previous 200 runs' scores (q chosen on
    training out-of-fold scores): robust to the whole score distribution drifting
  * the label-free PCA monitor from Phase 3 (flag if T^2 or SPE is over its 99% limit)
Savings come with 95% bootstrap CIs (test runs resampled, thresholds held fixed).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

from data import load_secom, time_split
from phase2 import build, lightgbm
from phase3 import PCAMonitor, load_tuned_params

SEED = 42
RATIOS = [1, 2, 5, 10, 15, 20, 30, 50, 100]


def cost(flag, y, R):
    flag, y = np.asarray(flag, bool), np.asarray(y)
    return float(flag.sum() + R * (y.astype(bool) & ~flag).sum())


def best_threshold(scores, y, R):
    """Threshold minimizing cost; 'flag if score >= thr'. +inf = flag nothing."""
    cands = np.r_[np.unique(scores), np.inf]
    costs = [cost(scores >= c, y, R) for c in cands]
    return float(cands[int(np.argmin(costs))])


def oof_scores(model, X, y, folds=4):
    s = np.full(len(X), np.nan)
    for tr, va in TimeSeriesSplit(n_splits=folds).split(X):
        s[va] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
    return s


def savings_ci(flag, y, R, n=2000, seed=SEED):
    """Bootstrap CI of (cost of cheaper trivial policy - cost of this policy) per 100 runs."""
    rng = np.random.default_rng(seed)
    flag, y = np.asarray(flag, bool), np.asarray(y)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        triv = min(cost(np.zeros(len(i), bool), y[i], R), float(len(i)))
        out.append(100 * (triv - cost(flag[i], y[i], R)) / len(i))
    return [round(float(v), 2) for v in np.percentile(out, [2.5, 97.5])]


def rolling_rank_flags(history, scores, q, window=200):
    """Flag a run if its score is in the top q of the previous `window` scored runs.

    Uses only scores seen before each run (no labels, no future scores), so it adapts when the whole
    score distribution drifts. history = scores before the period being flagged.
    """
    seq = list(history[-window:])
    flags = np.zeros(len(scores), bool)
    for i, s_ in enumerate(scores):
        flags[i] = s_ >= np.quantile(seq[-window:], 1 - q) if q > 0 else False
        seq.append(s_)
    return flags


QS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def best_q(oof, y, R, window=200):
    """Choose the flag rate q on training out-of-fold scores, applying the same rolling rule."""
    burn = window
    costs = []
    for q in QS:
        f = rolling_rank_flags(oof[:burn], oof[burn:], q, window)
        costs.append(cost(f, y[burn:], R))
    return QS[int(np.argmin(costs))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results/phase4")
    ap.add_argument("--phase2", default="../results/phase2/phase2_results.json")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    X, y, t = load_secom(args.data)
    X_tr, X_te, y_tr, y_te, t_tr, t_te = time_split(X, y, t, test_frac=0.3)
    params, k = load_tuned_params(args.phase2)
    pw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    model = build(lightgbm(pw, **params), k=k)

    print("Scoring: training out-of-fold (time-series CV) and test period")
    oof = oof_scores(model, X_tr, y_tr)
    m_oof = ~np.isnan(oof)
    test_s = model.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    mon = PCAMonitor().fit(X_tr[y_tr.values == 0])
    t2, spe = mon.score(X_te)
    pca_flag = (t2 > mon.t2_lim_) | (spe > mon.spe_lim_)

    # scores file for the dashboard
    t2_tr, spe_tr = mon.score(X_tr)
    pd.DataFrame({
        "time": t, "fail": y, "period": ["train"] * len(X_tr) + ["test"] * len(X_te),
        "model_score": np.r_[oof, test_s],  # train rows = out-of-fold (NaN for the first fold's training part)
        "t2": np.r_[t2_tr, t2], "spe": np.r_[spe_tr, spe],
    }).to_csv(out / "scores.csv", index=False)

    yte, ytr_o, oof_o = y_te.values, y_tr.values[m_oof], oof[m_oof]
    n_te, fails = len(yte), int(yte.sum())
    rows = []
    for R in RATIOS:
        thr = best_threshold(oof_o, ytr_o, R)
        flag = test_s >= thr
        thr_or = best_threshold(test_s, yte, R)
        q = best_q(oof_o, ytr_o, R)
        rank_flag = rolling_rank_flags(oof_o, test_s, q)
        none_c, all_c = cost(np.zeros(n_te, bool), yte, R), float(n_te)
        triv = min(none_c, all_c)
        row = {
            "R": R,
            "inspect_nothing": none_c, "inspect_everything": all_c,
            "cheaper_trivial": "nothing" if none_c <= all_c else "everything",
            "model_train_threshold": cost(flag, yte, R),
            "model_flagged": int(flag.sum()), "model_fails_caught": int((flag & (yte == 1)).sum()),
            "model_oracle_threshold": cost(test_s >= thr_or, yte, R),
            "model_rolling_rank": cost(rank_flag, yte, R), "rank_q": q,
            "rank_flagged": int(rank_flag.sum()), "rank_fails_caught": int((rank_flag & (yte == 1)).sum()),
            "pca_monitor": cost(pca_flag, yte, R),
        }
        for p in ["model_train_threshold", "model_oracle_threshold", "model_rolling_rank", "pca_monitor"]:
            row[f"{p}_savings_per_100"] = round(100 * (triv - row[p]) / n_te, 2)
        row["model_savings_ci"] = savings_ci(flag, yte, R)
        row["rank_savings_ci"] = savings_ci(rank_flag, yte, R)
        row["pca_savings_ci"] = savings_ci(pca_flag, yte, R)
        rows.append(row)
        print(f"  R={R:>3}: trivial best={row['cheaper_trivial']:10s} cost {triv:6.0f} | model {row['model_train_threshold']:6.0f}"
              f" (flags {row['model_flagged']}, catches {row['model_fails_caught']}/{fails}; savings/100 runs "
              f"{row['model_train_threshold_savings_per_100']:+.2f} {row['model_savings_ci']}) | oracle {row['model_oracle_threshold']:6.0f}"
              f" | top-{q:.0%} rolling {row['model_rolling_rank']:6.0f} ({row['model_rolling_rank_savings_per_100']:+.2f} "
              f"{row['rank_savings_ci']}) | PCA {row['pca_monitor']:6.0f}")
    df = pd.DataFrame(rows)

    breakeven = round(float(n_te / fails), 1)
    R_out = {
        "cost_model": "flagged run = 1 inspection; escaped fail = R inspections",
        "test_runs": n_te, "test_fails": fails,
        "breakeven_R_inspect_all_vs_none": breakeven,
        "pca_monitor_flags_on_test": int(pca_flag.sum()),
        "table": rows,
    }
    (out / "phase4_results.json").write_text(json.dumps(R_out, indent=2, default=float))
    df.to_csv(out / "cost_table.csv", index=False)
    print(f"\nBreak-even ratio (inspect everything = inspect nothing): R = {breakeven}")

    # plot: cost per 100 runs vs R
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    per100 = lambda c: 100 * df[c] / n_te
    ax[0].plot(df.R, per100("inspect_nothing"), "k--", label="inspect nothing")
    ax[0].plot(df.R, per100("inspect_everything"), "k:", label="inspect everything")
    ax[0].plot(df.R, per100("model_train_threshold"), "o-", c="tab:blue", label="model, threshold from training data")
    ax[0].plot(df.R, per100("model_oracle_threshold"), "s-", c="tab:orange", alpha=0.6, label="model, oracle threshold (not deployable)")
    ax[0].plot(df.R, per100("model_rolling_rank"), "D-", c="tab:green", label="model, flag top-q% of last 200 runs")
    ax[0].plot(df.R, per100("pca_monitor"), "^-", c="tab:purple", label="PCA T²/SPE monitor")
    ax[0].axvline(breakeven, c="gray", lw=1); ax[0].set_xscale("log")
    ax[0].set_xlabel("Cost ratio R = cost of an escaped fail / cost of one inspection")
    ax[0].set_ylabel("Cost per 100 runs (inspection units)"); ax[0].set_title("Test-period cost by policy")
    ax[0].legend(fontsize=8)
    s = df["model_train_threshold_savings_per_100"]
    lo, hi = np.array([c[0] for c in df.model_savings_ci]), np.array([c[1] for c in df.model_savings_ci])
    ax[1].fill_between(df.R, lo, hi, alpha=0.2, color="tab:blue", label="95% bootstrap CI")
    ax[1].plot(df.R, s, "o-", c="tab:blue", label="model (training threshold)")
    ax[1].plot(df.R, df["model_oracle_threshold_savings_per_100"], "s-", c="tab:orange", alpha=0.6, label="model (oracle threshold)")
    lo2, hi2 = np.array([c[0] for c in df.rank_savings_ci]), np.array([c[1] for c in df.rank_savings_ci])
    ax[1].fill_between(df.R, lo2, hi2, alpha=0.2, color="tab:green")
    ax[1].plot(df.R, df["model_rolling_rank_savings_per_100"], "D-", c="tab:green", label="model (rolling top-q%)")
    ax[1].axhline(0, c="k", lw=1); ax[1].axvline(breakeven, c="gray", lw=1); ax[1].set_xscale("log")
    ax[1].set_xlabel("Cost ratio R"); ax[1].set_ylabel("Savings vs cheaper trivial policy, per 100 runs")
    ax[1].set_title("Does the model pay for itself?"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "cost_curves.png", dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
