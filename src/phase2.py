"""Phase 2: honest validation, imbalance handling, tuning, and feature selection.

Run from src/:   python phase2.py --data ../data --out ../results/phase2 [--trials 40]

Rules this script follows
  * Every model choice is made with TIME-SERIES cross-validation inside the training period
    (expanding window: fit on earlier runs, validate on the next block). The test period
    (latest 30% of runs) is used exactly once, at the end, for the final comparison.
  * Anything that learns from data (cleaning, sensor selection, SMOTE) sits inside the
    pipeline, so it is re-fit on each fold's training part only.
  * A 'null' tuning run on shuffled labels shows how high CV ROC-AUC can climb from search luck alone.
  * Test results get 95% bootstrap confidence intervals: with only 26 test fails,
    differences of a few hundredths of ROC-AUC are usually noise.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import sklearn
from sklearn.base import clone
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from data import load_secom, time_split
from preprocess import DropCorrelated, DropLowVariance, DropSparseColumns, MedianImpute

SEED = 42
N_FOLDS = 4
_ver = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
L1 = {"l1_ratio": 1.0} if _ver >= (1, 8) else {"penalty": "l1"}


# ---------------------------------------------------------------- building blocks
def cleaning():
    return [("sparse", DropSparseColumns(0.5)), ("lowvar", DropLowVariance()),
            ("impute", MedianImpute()), ("corr", DropCorrelated(0.95))]


def logistic(C=0.1, weighted=True, l1=True):
    return LogisticRegression(**(L1 if l1 else {}), C=C, solver="liblinear",
                              class_weight="balanced" if weighted else None,
                              max_iter=3000, random_state=SEED)


def lightgbm(pos_weight=1.0, **params):
    base = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                random_state=SEED, verbose=-1, n_jobs=2)
    base.update(params)
    return LGBMClassifier(scale_pos_weight=pos_weight, **base)


def build(clf, k=None, resampler=None, scale=False):
    steps = cleaning()
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    if scale:
        steps.append(("scale", StandardScaler()))
    if resampler is not None:
        steps.append(("resample", resampler))
    steps.append(("clf", clf))
    return Pipeline(steps)


def ts_cv(model, X, y, folds=N_FOLDS):
    """Expanding-window CV. Returns per-fold ROC-AUC / PR-AUC and pooled out-of-fold scores."""
    roc, pr, oof_idx, oof = [], [], [], []
    for tr, va in TimeSeriesSplit(n_splits=folds).split(X):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        s = m.predict_proba(X.iloc[va])[:, 1]
        roc.append(roc_auc_score(y.iloc[va], s))
        pr.append(average_precision_score(y.iloc[va], s))
        oof_idx.extend(va); oof.extend(s)
    return {"roc_auc_mean": float(np.mean(roc)), "roc_auc_sd": float(np.std(roc)),
            "pr_auc_mean": float(np.mean(pr)), "fold_roc_auc": [round(r, 3) for r in roc]}


def bootstrap_ci(y, s, n=2000, seed=SEED):
    """Stratified bootstrap 95% CI for ROC-AUC and PR-AUC on a fixed test set."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rocs, prs = [], []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        rocs.append(roc_auc_score(y[idx], s[idx]))
        prs.append(average_precision_score(y[idx], s[idx]))
    return {"roc_auc": round(roc_auc_score(y, s), 3),
            "roc_auc_ci": [round(v, 3) for v in np.percentile(rocs, [2.5, 97.5])],
            "pr_auc": round(average_precision_score(y, s), 3),
            "pr_auc_ci": [round(v, 3) for v in np.percentile(prs, [2.5, 97.5])]}


# ---------------------------------------------------------------- experiments
def exp_imbalance(X, y, pw):
    """Same two models, four ways of dealing with ~7% fails."""
    setups = {
        "L1 logistic": {
            "none": build(logistic(weighted=False), scale=True),
            "class weights": build(logistic(), scale=True),
            "SMOTE": build(logistic(weighted=False), scale=True,
                           resampler=SMOTE(random_state=SEED, k_neighbors=5)),
            "undersample": build(logistic(weighted=False), scale=True,
                                 resampler=RandomUnderSampler(random_state=SEED)),
        },
        "LightGBM": {
            "none": build(lightgbm(1.0)),
            "class weights": build(lightgbm(pw)),
            "SMOTE": build(lightgbm(1.0), resampler=SMOTE(random_state=SEED, k_neighbors=5)),
            "undersample": build(lightgbm(1.0), resampler=RandomUnderSampler(random_state=SEED)),
        },
    }
    out = {}
    for model, variants in setups.items():
        out[model] = {}
        for name, pipe in variants.items():
            out[model][name] = ts_cv(pipe, X, y)
            print(f"  {model:12s} {name:14s} CV ROC-AUC {out[model][name]['roc_auc_mean']:.3f}"
                  f" ± {out[model][name]['roc_auc_sd']:.3f}")
    return out


def exp_tune(X, y, pw, trials):
    """Optuna (TPE) search; objective = mean time-series-CV ROC-AUC."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def lgb_obj(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 4, 31),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.1, 0.8),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
        )
        k = trial.suggest_categorical("k_sensors", [20, 40, 80, 160, "all"])
        model = build(lightgbm(pw, **params), k=None if k == "all" else k)
        return ts_cv(model, X, y)["roc_auc_mean"]

    def lr_obj(trial):
        C = trial.suggest_float("C", 1e-3, 1.0, log=True)
        k = trial.suggest_categorical("k_sensors", [10, 20, 40, 80, 160, "all"])
        model = build(logistic(C), k=None if k == "all" else k, scale=True)
        return ts_cv(model, X, y)["roc_auc_mean"]

    studies = {}
    for name, obj, n in [("LightGBM", lgb_obj, trials), ("L1 logistic", lr_obj, max(trials // 2, 10))]:
        t0 = time.time()
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st.optimize(obj, n_trials=n)
        studies[name] = st
        print(f"  {name:12s} best CV ROC-AUC {st.best_value:.3f} after {n} trials "
              f"({time.time()-t0:.0f}s): {st.best_params}")
    return studies


def exp_null(X, y, pw, trials, seeds=(0, 1, 2), groups=None):
    """Same LightGBM search, but on labels shuffled at random (no real signal).

    The best score such a search reaches is what tuning can 'find' in pure noise. If the real
    best CV score is not clearly above it, the tuning gain is mostly selection luck.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if groups is None:   # shuffle across the whole period (also destroys the fail-rate trend over time)
            y_null = pd.Series(rng.permutation(y.values), index=y.index)
        else:                # shuffle only within each group (e.g. week): keeps the fail-rate trend
            y_null = y.copy()
            for g in pd.unique(groups):
                m = np.asarray(groups == g)
                y_null.iloc[np.where(m)[0]] = rng.permutation(y.values[m])

        def obj(trial):
            params = dict(
                n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
                learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                num_leaves=trial.suggest_int("num_leaves", 4, 31),
                min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.1, 0.8),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            )
            k = trial.suggest_categorical("k_sensors", [20, 40, 80, 160, "all"])
            return ts_cv(build(lightgbm(pw, **params), k=None if k == "all" else k), X, y_null)["roc_auc_mean"]

        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st.optimize(obj, n_trials=trials)
        best.append(round(st.best_value, 4))
        kind = "shuffled labels" if groups is None else "labels shuffled within week"
        print(f"  {kind} (seed {seed}): best CV ROC-AUC {st.best_value:.3f}")
    return {"best_cv_roc_auc_on_shuffled_labels": best, "n_trials_each": trials}


def exp_k(X, y, pw, lgb_params):
    """How many sensors are enough? Univariate ANOVA ranking, re-fit inside every fold."""
    ks = [5, 10, 20, 40, 80, 160, "all"]
    out = {"L1 logistic": {}, "LightGBM": {}}
    for k in ks:
        kk = None if k == "all" else k
        out["L1 logistic"][str(k)] = ts_cv(build(logistic(0.1), k=kk, scale=True), X, y)
        out["LightGBM"][str(k)] = ts_cv(build(lightgbm(pw, **lgb_params), k=kk), X, y)
        print(f"  k={str(k):>4s}  L1 {out['L1 logistic'][str(k)]['roc_auc_mean']:.3f}"
              f"   LGBM {out['LightGBM'][str(k)]['roc_auc_mean']:.3f}")
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results/phase2")
    ap.add_argument("--trials", type=int, default=40)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    X, y, t = load_secom(args.data)
    X_tr, X_te, y_tr, y_te, *_ = time_split(X, y, t, test_frac=0.3)
    pw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    report = {"cv": f"TimeSeriesSplit({N_FOLDS}) on the {len(X_tr)} training runs"}

    print("\n[1] Imbalance handling (time-series CV, train period only)")
    report["imbalance"] = exp_imbalance(X_tr, y_tr, pw)

    print(f"\n[2] Optuna tuning ({args.trials} LightGBM trials)")
    studies = exp_tune(X_tr, y_tr, pw, args.trials)
    report["tuning"] = {n: {"best_cv_roc_auc": round(s.best_value, 4), "best_params": s.best_params,
                            "n_trials": len(s.trials)} for n, s in studies.items()}

    print(f"\n[2b] Null check: same LightGBM search on shuffled labels")
    report["null_tuning"] = exp_null(X_tr, y_tr, pw, args.trials)

    lgb_best = {k: v for k, v in studies["LightGBM"].best_params.items() if k != "k_sensors"}
    print("\n[3] Number of sensors kept (ANOVA top-k inside each fold)")
    report["k_curve"] = exp_k(X_tr, y_tr, pw, lgb_best)

    # ---- final, one-time test evaluation
    print("\n[4] Test period (latest 30% of runs), fit once on all training runs")
    def k_of(st):
        k = st.best_params["k_sensors"]; return None if k == "all" else k
    finalists = {
        "Phase 1 L1 logistic": build(logistic(0.1), scale=True),
        "Phase 1 LightGBM": build(lightgbm(pw)),
        "Tuned L1 logistic": build(logistic(studies["L1 logistic"].best_params["C"]),
                                   k=k_of(studies["L1 logistic"]), scale=True),
        "Tuned LightGBM": build(lightgbm(pw, **lgb_best), k=k_of(studies["LightGBM"])),
        "LightGBM, top-20 sensors": build(lightgbm(pw, **lgb_best), k=20),
    }
    report["test"] = {}
    test_scores = {}
    for name, m in finalists.items():
        s = m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        test_scores[name] = s
        report["test"][name] = bootstrap_ci(y_te, s)
        r = report["test"][name]
        print(f"  {name:26s} ROC-AUC {r['roc_auc']:.3f} [{r['roc_auc_ci'][0]:.3f}, {r['roc_auc_ci'][1]:.3f}]"
              f"   PR-AUC {r['pr_auc']:.3f}")
    report["test_no_skill_pr_auc"] = round(float(y_te.mean()), 4)

    # top sensors chosen by the ANOVA ranking on the full training period (for Phase 3)
    sel = build(lightgbm(pw, **lgb_best), k=20).fit(X_tr, y_tr)
    kept = np.array(sel.named_steps["corr"].keep_)
    report["top20_sensors_anova"] = kept[sel.named_steps["select"].get_support()].tolist()

    (out / "phase2_results.json").write_text(json.dumps(report, indent=2))
    plot(report, studies, out)
    print(f"\nSaved {out/'phase2_results.json'} and figures")


def plot(r, studies, out):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    # imbalance
    names = list(r["imbalance"]["L1 logistic"])
    xs = np.arange(len(names))
    for i, m in enumerate(["L1 logistic", "LightGBM"]):
        mu = [r["imbalance"][m][n]["roc_auc_mean"] for n in names]
        sd = [r["imbalance"][m][n]["roc_auc_sd"] for n in names]
        ax[0].bar(xs + (i - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=3, label=m)
    ax[0].set_xticks(xs, names); ax[0].axhline(0.5, c="gray", ls="--", lw=1)
    ax[0].set_ylim(0.3, 0.9); ax[0].set_ylabel("Time-series CV ROC-AUC (mean ± SD of 4 folds)")
    ax[0].set_title("Imbalance handling"); ax[0].legend(fontsize=8)
    # tuning history
    for m, st in studies.items():
        v = [tr.value for tr in st.trials]
        ax[1].plot(np.maximum.accumulate(v), label=f"{m} best so far")
        ax[1].scatter(range(len(v)), v, s=8, alpha=0.4)
    ax[1].set_xlabel("Optuna trial"); ax[1].set_ylabel("CV ROC-AUC"); ax[1].set_title("Tuning")
    ax[1].legend(fontsize=8)
    # k curve
    ks = list(r["k_curve"]["LightGBM"])
    for m in ["L1 logistic", "LightGBM"]:
        ax[2].errorbar(range(len(ks)), [r["k_curve"][m][k]["roc_auc_mean"] for k in ks],
                       yerr=[r["k_curve"][m][k]["roc_auc_sd"] for k in ks], marker="o", capsize=3, label=m)
    ax[2].set_xticks(range(len(ks)), ks); ax[2].set_xlabel("Sensors kept (ANOVA top-k)")
    ax[2].set_ylabel("CV ROC-AUC"); ax[2].set_title("How many sensors are enough?")
    ax[2].axhline(0.5, c="gray", ls="--", lw=1); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "phase2_cv.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    names = list(r["test"])
    for i, n in enumerate(names):
        v = r["test"][n]
        ax.errorbar(v["roc_auc"], i, xerr=[[v["roc_auc"] - v["roc_auc_ci"][0]], [v["roc_auc_ci"][1] - v["roc_auc"]]],
                    fmt="o", capsize=4)
    ax.set_yticks(range(len(names)), names); ax.axvline(0.5, c="gray", ls="--", lw=1)
    ax.set_xlabel("Test ROC-AUC with 95% bootstrap CI"); ax.set_title("Final test (latest 30% of runs)")
    fig.tight_layout(); fig.savefig(out / "phase2_test_ci.png", dpi=150)


if __name__ == "__main__":
    main()
