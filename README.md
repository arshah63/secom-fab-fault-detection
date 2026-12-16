# Semiconductor Fab Fault Detection (UCI SECOM)

Predict which wafer-production runs will fail final test, using 590 in-line sensor
signals from a real semiconductor fab (public UCI SECOM dataset: 1,567 runs, ~6.6% fails,
July–Oct 2008).

## Why this dataset is hard (and worth talking about in interviews)
- **Imbalance:** ~104 fails vs ~1,463 passes. A model that always says "pass" is 93% accurate, so
  accuracy is meaningless. We report PR-AUC, fail recall, and false-alarm rate.
- **Messy sensors:** many channels are mostly missing, constant, or near-duplicates.
- **Time order:** runs are timestamped. Training on early runs and testing on later ones is how
  a fab would actually deploy a model; a random split leaks future information and looks better
  than reality.

## Run it
**Colab:** upload `SECOM_Fault_Detection_Phase1.ipynb` or `SECOM_Fault_Detection_Phase2.ipynb` to
colab.research.google.com, then Runtime > Run all. Each asks you to upload `secom.data` and `secom_labels.data`
(Phase 2 clones this repo for its code and takes ~10 min).

**Terminal:**
```bash
python3 -m venv .venv && source .venv/bin/activate   # optional, keeps packages separate
pip install -r requirements.txt
# put secom.data and secom_labels.data in data/
cd src
python train_baselines.py --data ../data --out ../results            # Phase 1 (~1 min)
python phase2.py --data ../data --out ../results/phase2 --trials 40  # Phase 2 (~9 min)
```

## Phase 1 results (real data, Dec 2026)
Train: 1,096 earliest runs (78 fails, Jul 19 – Sep 26 2008). Test: 471 latest runs (26 fails, Sep 26 – Oct 17).
Cleaning kept 271 of 590 sensors.

| Model | Time-split test ROC-AUC | PR-AUC (no-skill 0.055) | Random 5-fold ROC-AUC |
|---|---|---|---|
| L1 logistic | 0.586 | 0.077 | 0.690 |
| Random forest | 0.551 | 0.066 | 0.752 |
| LightGBM | 0.609 | 0.078 | 0.698 |

Takeaways
- A random split overstates ROC-AUC by 0.10–0.20 compared with a realistic time-ordered split.
- The weekly fail rate drifts from ~20% in July to ~2–5% in September (`results/fail_rate_over_time.png`),
  so the process itself changed. Phase 2–3 should model or detect that drift.
- Thresholds set on train did not transfer well (e.g., random forest caught 0 of 26 test fails).

## Phase 2 results: imbalance, tuning, sensor selection
All choices made with 4-fold **time-series CV** inside the training period (expanding window; 6–26 fails per
validation block). Test period used once, with 95% stratified-bootstrap CIs (2,000 resamples).

| Question | Result |
|---|---|
| Class weights vs SMOTE vs undersampling vs nothing | No clear winner (LightGBM CV ROC-AUC 0.60–0.64, fold SD ±0.08–0.11); SMOTE slightly worst for both models |
| Does Optuna tuning help? (40 LightGBM trials) | CV ROC-AUC 0.635 → **0.752** (best: 80 ANOVA-selected sensors) |
| Null check: same search on shuffled labels (3 shuffles) | Best CV ROC-AUC 0.56–0.60, so ~0.06–0.10 of a tuned score can be search luck; 0.752 is well above it |
| How many sensors? (ANOVA top-k inside each fold) | LightGBM peaks near 80 sensors; L1 logistic stays 0.54–0.60 for any k |

**Final test (latest 30% of runs, 26 fails; no-skill PR-AUC 0.055)**

| Model | Test ROC-AUC [95% CI] | PR-AUC |
|---|---|---|
| Phase 1 L1 logistic | 0.586 [0.479, 0.682] | 0.077 |
| Phase 1 LightGBM | 0.609 [0.501, 0.712] | 0.078 |
| Tuned L1 logistic | 0.583 [0.459, 0.703] | 0.083 |
| Tuned LightGBM | 0.606 [0.499, 0.704] | 0.077 |
| LightGBM, top-20 sensors | 0.597 [0.488, 0.697] | 0.090 |

Takeaways
- Tuning found **real signal within Jul–Sep** (0.75 vs 0.56–0.60 on shuffled labels) that **did not carry into
  late Sep–Oct** (test ≈ 0.61, same as Phase 1). The fail patterns changed: consistent with the process drift in Phase 1.
- With 26 test fails the CIs are ~±0.10 wide, so the five models cannot be told apart on the test period.
- Lesson: on drifting process data, better CV tuning is not enough. Phase 3 targets the drift directly.

Figures: `results/phase2/phase2_cv.png`, `results/phase2/phase2_test_ci.png`; all numbers in `results/phase2/phase2_results.json`.

## Roadmap (about 4–5 weeks)
| Phase | Focus | Status |
|---|---|---|
| 1 | Time-ordered split, leakage-safe cleaning pipeline, 3 class-weighted baselines (L1 logistic, random forest, LightGBM), threshold chosen on train only | Done |
| 2 | Tuning with time-series CV (Optuna), class weights vs SMOTE, feature selection (how few sensors are enough?), null check on shuffled labels, bootstrap CIs | Done |
| 3 | Process view: SHAP top sensors and their trends, PCA + Hotelling T² / SPE multivariate control chart (unsupervised), drift between train and test periods | To do |
| 4 | Cost-based threshold (missed fail vs false alarm), Streamlit dashboard, 2-page write-up | To do |

## Author and disclosure
Ansh Shah (M.S. NanoEngineering, UC San Diego). The Phase 1 and Phase 2 code was developed with help from
Claude (Anthropic) under my direction; I ran, reviewed and am extending it.

## Data and credits
The data files are not included in this repo; download them from the UCI link below and place them in `data/`.

SECOM dataset: McCann, M. & Johnston, A. (2008), UCI Machine Learning Repository,
https://doi.org/10.24432/C54305 (CC BY 4.0).
