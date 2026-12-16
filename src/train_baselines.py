"""Phase 1: baseline fail/pass classifiers for SECOM.

Run:  python src/train_baselines.py --data data --out results

What it does
  1. Loads SECOM, sorts runs by time, trains on the first 70%, tests on the last 30%.
  2. Cleans sensors inside a Pipeline (fit on train only).
  3. Compares 3 models that handle the ~7% fail rate with class weights:
       - L1 logistic regression (sparse, interpretable)
       - Random forest
       - LightGBM (gradient-boosted trees)
  4. Picks each model's decision threshold from 5-fold out-of-fold predictions on
     the TRAINING set (target: catch >= 70% of fails), then applies it to the test set.
  5. Reports ROC-AUC, PR-AUC, fail recall, and false-alarm rate. Accuracy is not
     reported on purpose: predicting "pass" for everything already gets ~93%.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import load_secom, time_split
from preprocess import DropCorrelated, DropLowVariance, DropSparseColumns, MedianImpute

SEED = 42
# Pure L1 (lasso) penalty. scikit-learn >= 1.8 spells it l1_ratio=1; older versions use penalty="l1".
_ver = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
L1_ARGS = {"l1_ratio": 1.0} if _ver >= (1, 8) else {"penalty": "l1"}
TARGET_RECALL = 0.70


def cleaning_steps():
    return [
        ("sparse", DropSparseColumns(max_missing=0.5)),
        ("lowvar", DropLowVariance()),
        ("impute", MedianImpute()),
        ("corr", DropCorrelated(threshold=0.95)),
    ]


def make_models(pos_weight):
    return {
        "L1 logistic": Pipeline(
            cleaning_steps()
            + [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(
                    **L1_ARGS, C=0.1, solver="liblinear",
                    class_weight="balanced", max_iter=2000, random_state=SEED)),
            ]
        ),
        "Random forest": Pipeline(
            cleaning_steps()
            + [("clf", RandomForestClassifier(
                n_estimators=500, min_samples_leaf=3, class_weight="balanced_subsample",
                n_jobs=-1, random_state=SEED))]
        ),
        "LightGBM": Pipeline(
            cleaning_steps()
            + [("clf", LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                scale_pos_weight=pos_weight, random_state=SEED, verbose=-1))]
        ),
    }


def threshold_for_recall(y_true, scores, target):
    """Highest threshold that still catches `target` of the fails."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    ok = np.where(recall[:-1] >= target)[0]
    return float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])


def evaluate(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(roc_auc_score(y_true, scores), 4),
        "pr_auc": round(average_precision_score(y_true, scores), 4),
        "threshold": round(threshold, 4),
        "fail_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "false_alarm_rate": round(fp / (fp + tn), 4) if fp + tn else None,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, t = load_secom(args.data)
    X_tr, X_te, y_tr, y_te, t_tr, t_te = time_split(X, y, t, test_frac=0.3)

    summary = {
        "n_runs": len(X), "n_sensors": X.shape[1],
        "fail_rate_overall": round(y.mean(), 4),
        "train": {"n": len(X_tr), "fails": int(y_tr.sum()),
                  "from": str(t_tr.iloc[0]), "to": str(t_tr.iloc[-1])},
        "test": {"n": len(X_te), "fails": int(y_te.sum()),
                 "from": str(t_te.iloc[0]), "to": str(t_te.iloc[-1])},
        "pr_auc_no_skill_test": round(y_te.mean(), 4),
        "models": {},
    }

    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fig, ax = plt.subplots(figsize=(6, 4.5))

    for name, model in make_models(pos_weight).items():
        # Out-of-fold scores on TRAIN only -> choose the threshold without touching test.
        oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = threshold_for_recall(y_tr, oof, TARGET_RECALL)

        model.fit(X_tr, y_tr)
        scores = model.predict_proba(X_te)[:, 1]
        n_kept = len(model.named_steps["corr"].keep_)

        summary["models"][name] = {
            "sensors_after_cleaning": n_kept,
            "train_oof": evaluate(y_tr, oof, thr),
            "test_time_split": evaluate(y_te, scores, thr),
        }
        p, r, _ = precision_recall_curve(y_te, scores)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(y_te, scores):.3f})")
        print(f"{name:14s} sensors={n_kept:3d}  test ROC-AUC={summary['models'][name]['test_time_split']['roc_auc']:.3f}"
              f"  PR-AUC={summary['models'][name]['test_time_split']['pr_auc']:.3f}"
              f"  recall={summary['models'][name]['test_time_split']['fail_recall']}"
              f"  false-alarm={summary['models'][name]['test_time_split']['false_alarm_rate']}")

    ax.axhline(y_te.mean(), ls="--", c="gray", label=f"No skill ({y_te.mean():.3f})")
    ax.set_xlabel("Recall (fails caught)")
    ax.set_ylabel("Precision")
    ax.set_title("SECOM test set (latest 30% of runs)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pr_curves.png", dpi=150)

    # Fail rate over time: shows why a time-ordered split matters.
    fig2, ax2 = plt.subplots(figsize=(7, 3))
    weekly = y.groupby(t.dt.to_period("W")).mean()
    ax2.plot(weekly.index.to_timestamp(), weekly.values, marker="o", ms=3)
    ax2.axvline(t_te.iloc[0], c="red", ls="--", label="train | test")
    ax2.set_ylabel("Weekly fail rate")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(out / "fail_rate_over_time.png", dpi=150)

    (out / "baseline_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out/'baseline_results.json'}")


if __name__ == "__main__":
    main()
