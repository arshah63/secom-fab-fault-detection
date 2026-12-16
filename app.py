"""SECOM fault-detection dashboard.

Run from the repo root (after running src/phase2.py, phase3.py, phase4.py):
    pip install -r requirements.txt
    streamlit run app.py
Needs data/secom.data and data/secom_labels.data plus the results/ folder.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from data import load_secom, time_split  # noqa: E402
from phase4 import best_q, best_threshold, cost, rolling_rank_flags  # noqa: E402
from spc import cusum, ewma, phase1_limits, western_electric  # noqa: E402

st.set_page_config(page_title="SECOM fab fault detection", layout="wide")
RES = ROOT / "results"


@st.cache_data
def load_all():
    X, y, t = load_secom(ROOT / "data")
    scores = pd.read_csv(RES / "phase4" / "scores.csv", parse_dates=["time"])
    drift = pd.read_csv(RES / "phase3" / "sensor_drift.csv", index_col=0)
    p3 = json.loads((RES / "phase3" / "phase3_results.json").read_text())
    p4 = json.loads((RES / "phase4" / "phase4_results.json").read_text())
    return X, y, t, scores, drift, p3, p4


try:
    X, y, t, scores, drift, p3, p4 = load_all()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Put the SECOM files in data/ and run src/phase2.py, "
             "phase3.py and phase4.py first.")
    st.stop()

X_tr, X_te, y_tr, y_te, t_tr, t_te = time_split(X, y, t, test_frac=0.3)
cut = t_te.iloc[0]

st.title("Semiconductor fab fault detection (UCI SECOM, public data)")
st.caption(f"{len(X):,} production runs · {X.shape[1]} sensors · {int(y.sum())} fails · "
           f"train = earliest 70% (to {t_tr.iloc[-1].date()}), test = latest 30%")

tab_dec, tab_spc, tab_drift, tab_about = st.tabs(["Decision (cost)", "SPC charts", "Drift", "About"])

# ------------------------------------------------------------------ decision
with tab_dec:
    st.subheader("Should we inspect a run? Pick how expensive an escaped fail is")
    R = st.slider("Cost ratio R: one escaped fail costs as much as R inspections", 1, 100, 20)
    tr = scores[(scores.period == "train") & scores.model_score.notna()]
    te = scores[scores.period == "test"]
    oof, ytr = tr.model_score.values, tr.fail.values
    s_te, yte = te.model_score.values, te.fail.values
    thr = best_threshold(oof, ytr, R)
    q = best_q(oof, ytr, R)
    policies = {
        "Inspect nothing": np.zeros(len(yte), bool),
        "Inspect everything": np.ones(len(yte), bool),
        "Model, threshold set on training data": s_te >= thr,
        f"Model, flag top {q:.0%} of last 200 runs": rolling_rank_flags(oof, s_te, q),
        "Model, oracle threshold (hindsight, not deployable)": s_te >= best_threshold(s_te, yte, R),
    }
    rows = [{"Policy": k, "Runs inspected": int(f.sum()), "Fails caught": f"{int((f & (yte == 1)).sum())}/{int(yte.sum())}",
             "Cost per 100 runs": round(100 * cost(f, yte, R) / len(yte), 1)} for k, f in policies.items()]
    df = pd.DataFrame(rows)
    best_trivial = min(df.loc[0, "Cost per 100 runs"], df.loc[1, "Cost per 100 runs"])
    df["vs. cheaper trivial policy"] = (best_trivial - df["Cost per 100 runs"]).round(1)
    st.dataframe(df, hide_index=True, width="stretch")
    be = p4["breakeven_R_inspect_all_vs_none"]
    st.info(f"Break-even at R ≈ {be}: below it, inspecting nothing is cheaper than inspecting everything; above it, "
            "inspect everything. On this test period no deployable model policy beats the cheaper trivial policy "
            "(see Phase 4 in the README): the model's ranking is too weak (ROC-AUC ≈ 0.6) and its scores drift.")
    st.image(str(RES / "phase4" / "cost_curves.png"), caption="Cost and savings across all cost ratios (test period)")

# ------------------------------------------------------------------ SPC
with tab_spc:
    st.subheader("Control charts for any sensor")
    c1, c2, c3 = st.columns([2, 1, 1])
    default = ["s059", "s247", "s033", "s129", "s460", "s031"]
    options = default + [s for s in drift.index if s not in default]
    sensor = c1.selectbox("Sensor (first six = model's top SHAP sensors; rest sorted by drift)", options)
    sig_kind = c2.radio("Sigma estimate", ["long-term (SD)", "short-term (MR-bar/1.128)"])
    lam = c3.slider("EWMA λ", 0.05, 0.5, 0.2, 0.05)
    center, sig_st, sig_lt, n_base = phase1_limits(X_tr.loc[y_tr.values == 0, sensor])
    sigma = sig_lt if sig_kind.startswith("long") else sig_st
    x = X[sensor].values
    we = western_electric(x, center, sigma)
    z, e_hi, e_lo = ewma(x, center, sigma, lam=lam)
    c_hi, c_lo, h, c_sig = cusum(x, center, sigma)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("σ long / short", f"{sig_lt / sig_st:.2f}", help=">1 means autocorrelated or drifting")
    m2.metric("WE alarms, training passes", f"{we['any'][:len(X_tr)][y_tr.values == 0].mean():.0%}")
    m3.metric("WE alarms, test passes", f"{we['any'][len(X_tr):][y_te.values == 0].mean():.0%}")
    m4.metric("CUSUM signals", int(len(c_sig)))
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax[0].scatter(t[~we["any"]], x[~we["any"]], s=3, c="gray", alpha=0.5, label="in control")
    ax[0].scatter(t[we["any"]], x[we["any"]], s=6, c="orange", label="Western Electric alarm")
    ax[0].scatter(t[y == 1], x[y.values == 1], s=14, facecolors="none", edgecolors="red", label="fail")
    for v, ls in [(center, "-"), (center + 3 * sigma, "--"), (center - 3 * sigma, "--")]:
        ax[0].axhline(v, c="green", ls=ls, lw=1)
    ax[0].set_ylabel(f"{sensor} (individuals)"); ax[0].legend(fontsize=7, loc="upper right")
    ax[1].plot(t, z, lw=0.8); ax[1].plot(t, e_hi, "g--", lw=0.8); ax[1].plot(t, e_lo, "g--", lw=0.8)
    ax[1].set_ylabel(f"EWMA (λ={lam})")
    ax[2].plot(t, c_hi, lw=0.8, label="CUSUM+"); ax[2].plot(t, c_lo, lw=0.8, label="CUSUM−")
    ax[2].axhline(h, c="green", ls="--", lw=1)
    ax[2].scatter(t.iloc[c_sig], np.full(len(c_sig), h), marker="v", s=12, c="red", label="signal (reset)")
    ax[2].set_ylabel("CUSUM"); ax[2].legend(fontsize=7)
    for a in ax:
        a.axvline(cut, c="blue", ls=":", lw=1)
    fig.tight_layout(); st.pyplot(fig)
    st.caption("Phase I limits from training-period passes, trimmed of points beyond 3σ. Blue dotted line = "
               "train | test. No Cpk/Ppk: SECOM has no specification limits.")
    st.image(str(RES / "spc" / "p_chart.png"), caption="p-chart of daily fail fraction")

# ------------------------------------------------------------------ drift
with tab_drift:
    d = p3["drift"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Sensors shifted (KS, Bonferroni)", f"{d['ks_significant_bonferroni']}/{d['sensors_tested']}")
    c2.metric("Sensors with PSI > 0.25", d["psi_over_0.25"])
    c3.metric("Adversarial ROC-AUC (train vs test period)", d["adversarial_validation_roc_auc"])
    st.dataframe(drift.round(4), width="stretch", height=320)
    st.image(str(RES / "phase3" / "pca_control_chart.png"), caption="PCA Hotelling T² / SPE monitor")

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown((ROOT / "REPORT.md").read_text() if (ROOT / "REPORT.md").exists() else "See README.md")
