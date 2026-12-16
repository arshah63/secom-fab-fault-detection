"""Phase 3: is the drop on later runs really process drift? Which sensors matter and which moved?

Run from src/:   python phase3.py --data ../data --out ../results/phase3

Experiments
  A. SHAP: which sensors drive the tuned LightGBM's fail predictions (LightGBM's built-in TreeSHAP).
  B. Drift, without labels: per-sensor Kolmogorov-Smirnov test (train period vs test period), PSI, and
     "adversarial validation" (can a model tell which period a run came from?).
  C. Overlap: are the sensors the model relies on the ones that drifted? Trend plots over time.
  D. Walk-forward retraining over the test period: static model vs refit on all earlier runs vs refit on
     only the most recent runs. Assumes a run's pass/fail label is known before the next block starts.
  F. Time confound: the fail rate fell from ~20% to ~3% over the training period, so anything that tracks
     time can 'predict' fails. Compares (1) the timestamp alone as a predictor, (2) each top sensor's ROC-AUC
     overall vs within single weeks, and (3) Phase 2's tuning against labels shuffled only WITHIN each week,
     which keeps the fail-rate trend but removes any real run-level signal.
  E. Label-free monitoring: PCA fitted on PASS runs of the training period; Hotelling T^2 (variation inside
     the normal pattern) and SPE / Q (variation the normal pattern cannot explain), with empirical
     99th-percentile control limits.
Labels from the test period are used only to SCORE these methods, never to fit or tune them
(except D, where earlier test blocks become training data, as they would in a real fab).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import load_secom, time_split
from phase2 import bootstrap_ci, build, cleaning, exp_null, lightgbm

SEED = 42


def load_tuned_params(path):
    """Best LightGBM settings found in Phase 2 (falls back to Phase 1 defaults)."""
    try:
        best = json.loads(Path(path).read_text())["tuning"]["LightGBM"]["best_params"]
        k = best.pop("k_sensors")
        return best, (None if k == "all" else k)
    except (FileNotFoundError, KeyError):
        return {}, None


# ------------------------------------------------------------------ A. SHAP
def shap_importance(model, X):
    """Mean |SHAP| per sensor (log-odds units) from LightGBM's native TreeSHAP."""
    Xt = model[:-1].transform(X)
    names = np.asarray(Xt.columns) if hasattr(Xt, "columns") else None
    if names is None:  # SelectKBest returns a numpy array; recover the kept column names
        kept = np.asarray(model.named_steps["corr"].keep_)
        names = kept[model.named_steps["select"].get_support()] if "select" in model.named_steps else kept
    contrib = model.named_steps["clf"].predict(Xt, pred_contrib=True)[:, :-1]  # last column = bias
    return pd.Series(np.abs(contrib).mean(0), index=names).sort_values(ascending=False)


# ------------------------------------------------------------------ B. drift
def psi(a, b, bins=10):
    """Population stability index of b relative to a, using a's deciles as bins."""
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a) + 1e-4
    pb = np.histogram(b, edges)[0] / len(b) + 1e-4
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def drift_tests(X_tr, X_te):
    clean = Pipeline(cleaning()).fit(X_tr)
    A, B = clean.transform(X_tr), clean.transform(X_te)
    rows = []
    for c in A.columns:
        ks = ks_2samp(A[c], B[c])
        rows.append({"sensor": c, "ks_stat": ks.statistic, "ks_p": ks.pvalue, "psi": psi(A[c].values, B[c].values)})
    df = pd.DataFrame(rows).set_index("sensor").sort_values("ks_stat", ascending=False)
    df["significant_bonferroni"] = df["ks_p"] < 0.05 / len(df)

    # adversarial validation: label each run by period, see if a model can tell them apart
    period = np.r_[np.zeros(len(A)), np.ones(len(B))]
    allX = pd.concat([A, B], ignore_index=True)
    adv = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=SEED, verbose=-1, n_jobs=2)
    s = cross_val_predict(adv, allX, period, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          method="predict_proba")[:, 1]
    adv.fit(allX, period)
    adv_imp = pd.Series(adv.booster_.feature_importance("gain"), index=allX.columns).sort_values(ascending=False)
    return df, float(roc_auc_score(period, s)), adv_imp


# ------------------------------------------------------------------ D. walk-forward
def walk_forward(X, y, n_train, params, k, n_blocks=4, window=500):
    """Score the test period block by block under three retraining policies."""
    pw = lambda yy: float((yy == 0).sum() / max((yy == 1).sum(), 1))
    edges = np.linspace(n_train, len(X), n_blocks + 1).astype(int)
    scores = {"static (train once)": [], "expanding (all earlier runs)": [], f"sliding (last {window} runs)": []}
    static = build(lightgbm(pw(y.iloc[:n_train]), **params), k=k).fit(X.iloc[:n_train], y.iloc[:n_train])
    blocks = []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        Xb = X.iloc[b0:b1]
        scores["static (train once)"].append(static.predict_proba(Xb)[:, 1])
        exp = build(lightgbm(pw(y.iloc[:b0]), **params), k=k).fit(X.iloc[:b0], y.iloc[:b0])
        scores["expanding (all earlier runs)"].append(exp.predict_proba(Xb)[:, 1])
        lo = max(0, b0 - window)
        sl = build(lightgbm(pw(y.iloc[lo:b0]), **params), k=k).fit(X.iloc[lo:b0], y.iloc[lo:b0])
        scores[f"sliding (last {window} runs)"].append(sl.predict_proba(Xb)[:, 1])
        blocks.append({"runs": int(b1 - b0), "fails": int(y.iloc[b0:b1].sum())})
    y_test = y.iloc[n_train:].values
    out = {name: bootstrap_ci(y_test, np.concatenate(v)) for name, v in scores.items()}
    return out, blocks


# ------------------------------------------------------------------ E. PCA monitoring
class PCAMonitor:
    """PCA on normal (pass) runs; Hotelling T^2 and SPE with empirical control limits."""

    def __init__(self, var=0.80, limit_q=0.99):
        self.var, self.limit_q = var, limit_q

    def fit(self, X):
        self.prep_ = Pipeline(cleaning() + [("scale", StandardScaler())]).fit(X)
        Z = np.clip(self.prep_.transform(X), -10, 10)
        self.pca_ = PCA(n_components=self.var, svd_solver="full", random_state=SEED).fit(Z)
        t2, spe = self._stats(Z)
        self.t2_lim_, self.spe_lim_ = np.quantile(t2, self.limit_q), np.quantile(spe, self.limit_q)
        return self

    def _stats(self, Z):
        T = self.pca_.transform(Z)
        t2 = np.sum(T ** 2 / self.pca_.explained_variance_, axis=1)
        spe = np.sum((Z - self.pca_.inverse_transform(T)) ** 2, axis=1)
        return t2, spe

    def score(self, X):
        return self._stats(np.clip(self.prep_.transform(X), -10, 10))


def monitor_summary(mon, X, y, label):
    t2, spe = mon.score(X)
    alarm = (t2 > mon.t2_lim_) | (spe > mon.spe_lim_)
    yv = np.asarray(y)
    return {
        "period": label, "runs": len(yv), "fails": int(yv.sum()),
        "alarm_rate_on_passes": round(float(alarm[yv == 0].mean()), 3),
        "fails_alarmed": f"{int(alarm[yv == 1].sum())}/{int(yv.sum())}",
        "t2_roc_auc": round(roc_auc_score(yv, t2), 3),
        "spe_roc_auc": round(roc_auc_score(yv, spe), 3),
    }, t2, spe


# ------------------------------------------------------------------ F. time confound
def within_week_auc(v, y, week, min_fails=2, min_passes=5):
    """ROC-AUC of one sensor overall vs inside single weeks (fail-weighted average)."""
    m = v.notna().values
    overall = roc_auc_score(y[m], v[m])
    aucs, w = [], []
    for g in pd.unique(week):
        sel = m & (week == g)
        yy = y.values[sel]
        if yy.sum() >= min_fails and (yy == 0).sum() >= min_passes:
            aucs.append(roc_auc_score(yy, v.values[sel])); w.append(yy.sum())
    return {"overall_auc": round(float(overall), 3), "within_week_auc": round(float(np.average(aucs, weights=w)), 3),
            "weeks_used": len(aucs)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results/phase3")
    ap.add_argument("--phase2", default="../results/phase2/phase2_results.json")
    ap.add_argument("--trials", type=int, default=40, help="Optuna trials per within-week null run (0 = skip)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    X, y, t = load_secom(args.data)
    X_tr, X_te, y_tr, y_te, t_tr, t_te = time_split(X, y, t, test_frac=0.3)
    n_tr = len(X_tr)
    params, k = load_tuned_params(args.phase2)
    pw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    R = {"model": {"lightgbm_params": params, "k_sensors": k}}

    print("[A] SHAP importance (tuned LightGBM fit on the training period)")
    model = build(lightgbm(pw, **params), k=k).fit(X_tr, y_tr)
    shap_tr, shap_te = shap_importance(model, X_tr), shap_importance(model, X_te)
    top = shap_tr.head(15)
    R["shap_top15_train"] = top.round(4).to_dict()
    rank_te = shap_te.rank(ascending=False)
    R["shap_top15_rank_in_test_period"] = {s: int(rank_te[s]) for s in top.index}
    print("  top 8:", ", ".join(top.index[:8]))

    print("[B] Drift between training and test periods (no labels used)")
    drift, adv_auc, adv_imp = drift_tests(X_tr, X_te)
    n_sig = int(drift["significant_bonferroni"].sum())
    R["drift"] = {
        "sensors_tested": len(drift),
        "ks_significant_bonferroni": n_sig,
        "psi_over_0.25": int((drift["psi"] > 0.25).sum()),
        "adversarial_validation_roc_auc": round(adv_auc, 3),
        "top10_ks": drift.head(10)[["ks_stat", "psi"]].round(3).to_dict("index"),
        "top10_adversarial": adv_imp.head(10).round(1).to_dict(),
    }
    print(f"  {n_sig}/{len(drift)} sensors shifted (KS, Bonferroni p<0.05); "
          f"{R['drift']['psi_over_0.25']} with PSI>0.25; adversarial ROC-AUC {adv_auc:.3f}")

    print("[C] Overlap: model's top-15 sensors vs drift ranking")
    ks_rank = drift["ks_stat"].rank(ascending=False)
    overlap = {s: {"shap_rank": i + 1, "ks_rank": int(ks_rank[s]), "ks_stat": round(float(drift.loc[s, "ks_stat"]), 3),
                   "shifted": bool(drift.loc[s, "significant_bonferroni"])}
               for i, s in enumerate(top.index) if s in drift.index}
    R["overlap"] = overlap
    n_shift_top = sum(v["shifted"] for v in overlap.values())
    R["top15_shap_that_shifted"] = n_shift_top
    print(f"  {n_shift_top}/15 of the model's top sensors shifted significantly "
          f"(vs {n_sig/len(drift):.0%} of all sensors)")

    print("[D] Walk-forward retraining over the test period (4 blocks)")
    wf, blocks = walk_forward(X, y, n_tr, params, k)
    R["walk_forward"] = {"blocks": blocks, "results": wf}
    for name, r in wf.items():
        print(f"  {name:30s} ROC-AUC {r['roc_auc']:.3f} [{r['roc_auc_ci'][0]:.3f}, {r['roc_auc_ci'][1]:.3f}]  PR-AUC {r['pr_auc']:.3f}")

    print("[F] Time confound")
    week = t_tr.dt.to_period("W").astype(str).values
    tnum = t_tr.astype("int64").values
    R["time_confound"] = {
        "timestamp_only_roc_auc_train": round(roc_auc_score(y_tr, -tnum), 3),
        "timestamp_only_roc_auc_test": round(roc_auc_score(y_te, -t_te.astype("int64").values), 3),
        # same 4 expanding-window folds as Phase 2, so it compares directly with Phase 2's CV scores
        "timestamp_only_ts_cv_folds": [round(roc_auc_score(y_tr.iloc[v], -tnum[v]), 3)
                                       for _, v in TimeSeriesSplit(4).split(X_tr)],
        "top_sensors": {s: within_week_auc(X_tr[s], y_tr, week) | {"corr_with_time": round(float(
            pd.Series(tnum).corr(X_tr[s].reset_index(drop=True))), 2)} for s in top.index[:6]},
    }
    print(f"  timestamp alone: train ROC-AUC {R['time_confound']['timestamp_only_roc_auc_train']:.3f}, "
          f"test {R['time_confound']['timestamp_only_roc_auc_test']:.3f}, "
          f"Phase 2 CV folds mean {np.mean(R['time_confound']['timestamp_only_ts_cv_folds']):.3f}")
    for s_, v in R["time_confound"]["top_sensors"].items():
        print(f"  {s_}: overall {v['overall_auc']:.3f} -> within-week {v['within_week_auc']:.3f} (time corr {v['corr_with_time']:+.2f})")
    if args.trials > 0:
        print(f"  Phase 2 search ({args.trials} trials) on labels shuffled within week:")
        R["time_confound"]["within_week_null"] = exp_null(X_tr, y_tr, pw, args.trials, groups=week)

    print("[E] PCA + Hotelling T^2 / SPE monitor fitted on training-period PASS runs")
    # Honest in-period check: fit on passes from the first 70% of the training period, score the rest.
    c = int(n_tr * 0.7)
    mon_v = PCAMonitor().fit(X_tr.iloc[:c][y_tr.iloc[:c].values == 0])
    s_val, _, _ = monitor_summary(mon_v, X_tr.iloc[c:], y_tr.iloc[c:], "late train (held out)")
    # Deployed monitor: fit on all training-period passes. Its train-period numbers are in-sample (optimistic).
    mon = PCAMonitor().fit(X_tr[y_tr.values == 0])
    s_tr, t2_tr, spe_tr = monitor_summary(mon, X_tr, y_tr, "train (in-sample)")
    s_te, t2_te, spe_te = monitor_summary(mon, X_te, y_te, "test period")
    R["pca_monitor"] = {"components": int(mon.pca_.n_components_), "variance_explained": 0.80,
                        "limits": "99th percentile of training pass runs", "train_in_sample": s_tr, "late_train_held_out": s_val, "test": s_te}
    for s in (s_tr, s_val, s_te):
        print(f"  {s['period']:22s} alarms on passes {s['alarm_rate_on_passes']:.1%}  fails alarmed {s['fails_alarmed']}"
              f"  T2 ROC-AUC {s['t2_roc_auc']:.3f}  SPE ROC-AUC {s['spe_roc_auc']:.3f}")

    (out / "phase3_results.json").write_text(json.dumps(R, indent=2, default=float))
    drift.round(5).to_csv(out / "sensor_drift.csv")
    plots(out, X, y, t, n_tr, top, drift, adv_auc, wf, mon,
          np.r_[t2_tr, t2_te], np.r_[spe_tr, spe_te])
    print(f"\nSaved {out}")


def plots(out, X, y, t, n_tr, top, drift, adv_auc, wf, mon, t2, spe):
    cut = t.iloc[n_tr]
    # 1. SHAP + drift
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    shifted = drift["significant_bonferroni"].reindex(top.index).fillna(False)
    ax[0].barh(top.index[::-1], top.values[::-1],
               color=["tab:red" if s else "tab:blue" for s in shifted[::-1]])
    ax[0].set_xlabel("Mean |SHAP| (log-odds), training period")
    ax[0].set_title("Model's top 15 sensors (red = shifted between periods)")
    ax[1].hist(drift["ks_stat"], bins=40, edgecolor="black")
    ax[1].axvline(drift.loc[drift["significant_bonferroni"], "ks_stat"].min(), c="red", ls="--",
                  label="Bonferroni significance")
    ax[1].set_xlabel("KS statistic (train period vs test period)"); ax[1].set_ylabel("Sensors")
    ax[1].set_title(f"Sensor drift  |  adversarial ROC-AUC = {adv_auc:.2f}"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "shap_and_drift.png", dpi=150)

    # 2. trends of the top 6 sensors
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    for a, s in zip(axes.ravel(), top.index[:6]):
        v = X[s]
        a.scatter(t[y == 0], v[y == 0], s=3, alpha=0.35, c="gray", label="pass")
        a.scatter(t[y == 1], v[y == 1], s=12, c="red", label="fail")
        a.plot(t, v.rolling(50, min_periods=10).median(), c="black", lw=1.2, label="rolling median (50 runs)")
        a.axvline(cut, c="blue", ls="--", lw=1)
        a.set_title(f"{s}  (KS={drift.loc[s, 'ks_stat']:.2f})" if s in drift.index else s, fontsize=9)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    for a in axes[-1]:
        a.tick_params(axis="x", rotation=30)
    fig.suptitle("Top-6 SHAP sensors over time (blue line = train | test)")
    fig.tight_layout(); fig.savefig(out / "top_sensor_trends.png", dpi=150)

    # 3. walk-forward
    fig, ax = plt.subplots(figsize=(7, 3))
    names = list(wf)
    for i, n in enumerate(names):
        r = wf[n]
        ax.errorbar(r["roc_auc"], i, xerr=[[r["roc_auc"] - r["roc_auc_ci"][0]], [r["roc_auc_ci"][1] - r["roc_auc"]]],
                    fmt="o", capsize=4)
    ax.set_yticks(range(len(names)), names); ax.axvline(0.5, c="gray", ls="--", lw=1)
    ax.set_xlabel("Test-period ROC-AUC with 95% bootstrap CI"); ax.set_title("Retraining policy")
    fig.tight_layout(); fig.savefig(out / "walk_forward.png", dpi=150)

    # 4. control charts
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for a, v, lim, name in [(ax[0], t2, mon.t2_lim_, "Hotelling T²"), (ax[1], spe, mon.spe_lim_, "SPE (Q)")]:
        a.scatter(t[y == 0], v[y == 0], s=4, c="gray", alpha=0.5, label="pass")
        a.scatter(t[y == 1], v[y == 1], s=14, c="red", label="fail")
        a.axhline(lim, c="orange", lw=1.5, label="99% limit (train passes)")
        a.axvline(cut, c="blue", ls="--", lw=1)
        a.set_yscale("log"); a.set_ylabel(name)
    ax[0].legend(fontsize=8, loc="upper left")
    ax[0].set_title(f"PCA monitor ({mon.pca_.n_components_} components, 80% variance), fitted on training-period passes")
    fig.tight_layout(); fig.savefig(out / "pca_control_chart.png", dpi=150)


if __name__ == "__main__":
    main()
