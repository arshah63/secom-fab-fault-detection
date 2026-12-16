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
**Colab:** upload any `SECOM_Fault_Detection_Phase*.ipynb` notebook to
colab.research.google.com, then Runtime > Run all. Each asks you to upload `secom.data` and `secom_labels.data`
(Phases 2–4 clone this repo for their code; ~10, ~7 and ~1 min). Phase 3 and SPC share
`SECOM_Fault_Detection_Phase3_SPC.ipynb`.

**Terminal:**
```bash
python3 -m venv .venv && source .venv/bin/activate   # optional, keeps packages separate
pip install -r requirements.txt
# put secom.data and secom_labels.data in data/
cd src
python train_baselines.py --data ../data --out ../results            # Phase 1 (~1 min)
python phase2.py --data ../data --out ../results/phase2 --trials 40  # Phase 2 (~9 min)
python phase3.py --data ../data --out ../results/phase3 --trials 40  # Phase 3 (~6 min; --trials 0 skips the null rerun)
python spc.py    --data ../data --out ../results/spc                 # SPC charts (~10 s)
python phase4.py --data ../data --out ../results/phase4              # cost-based decisions (~15 s)
cd .. && streamlit run app.py                                        # interactive dashboard
```
A 2-page summary of the whole project is in **[REPORT.md](REPORT.md)**.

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

## Phase 3 results: why the gain did not carry forward
| Question | Result |
|---|---|
| Did the process shift? (no labels) | Yes, strongly: 171 of 271 sensors differ between periods (KS, Bonferroni); 122 with PSI > 0.25; a model tells the periods apart with ROC-AUC 0.996 (adversarial validation) |
| Are the model's sensors the shifted ones? | 11 of its top 15 (SHAP) shifted, vs 63% of all sensors: drift is broad, not specific to the model's sensors |
| Is the model just learning time? (fail rate ~20% → ~3%) | Timestamp alone: ROC-AUC 0.70 over the pooled training period, but **0.53 on Phase 2's CV folds**. Labels shuffled within each week (keeps the trend) let tuning reach only 0.55–0.62, below the real 0.752. So the in-period signal is real, not time |
| ...but single sensors? | Partly time proxies: s129 0.60 overall → 0.51 within weeks; s059 0.76 → 0.65 (keeps real signal) |
| Does retraining on newer runs help? (4 test blocks) | No: expanding window 0.621 [0.500, 0.728], static 0.606, last-500-runs window 0.483. With ~6 fails per block there is little new to learn from |
| Label-free PCA monitor (T² / SPE), fit on passes | Honest held-out check: fit on early training passes, it flags 89% of later normal runs, and SPE ROC-AUC is 0.49 (test 0.57). The 0.81 in-sample number is optimistic and not used |

Takeaways
- The process moved a lot, and in many sensors at once. A monitor or model frozen on one period goes stale within weeks.
- The run-level fail signal that exists in Jul–Sep is real but weak, and it did not hold in Oct; retraining did not recover it.
- Honest limits: KS p-values assume independent runs (they are not), and walk-forward blocks have only ~6 fails each.

## SPC: classic control charts (`src/spc.py`, `results/spc/`)
| Chart | Result |
|---|---|
| p-chart, daily fail fraction (p̄ = 0.070 from training period) | 3 of 78 days above UCL: Jul 29, Aug 10, Aug 17 (all in the high-fail early period) |
| Individuals charts + Western Electric rules, Phase I limits from training passes | Long-term/short-term sigma ratio 1.1–3.0 (s129: 3.0). With textbook MR-bar sigma, 3σ limits flag up to 25% of normal training runs (s129), so limits use long-term sigma |
| EWMA (λ=0.2) and CUSUM (k=0.5σ, h=5σ, reset after signal) | Catch s129's step change on Sep 19–20, a week before the test period starts |
| Do single-sensor alarms predict fails? | No: on the test period, fail rates are about the same in alarmed vs non-alarmed runs (e.g. s033 EWMA 5.6% vs 5.5%) |
| Process capability (Cpk/Ppk) | Not computed: sensors are anonymized and have no specification limits |

Takeaway: classic SPC detects **when the process moved** (s129 step, early high-fail days), but single-sensor
alarms do not tell good runs from bad ones here. Fails depend on combinations of sensors, which is why the
multivariate and ML views are needed.

## Phase 4 results: does any policy pay for itself?
Cost model: each flagged run = 1 inspection; each escaped fail = R inspections (R swept 1–100; SECOM has no cost data).
Break-even between "inspect nothing" and "inspect everything" is R ≈ 18 (471 test runs / 26 fails).

| Policy (test period) | Result vs the cheaper trivial policy |
|---|---|
| Model, score threshold chosen on training out-of-fold scores | Never better; loses 60 inspections per 100 runs at R = 30 (scores shifted down, too few runs flagged) |
| Model, flag top q% of the last 200 runs (q chosen on training data) | About half the loss of a fixed threshold; still not better (95% CIs include or sit below 0) |
| PCA T² / SPE monitor (label-free) | Never better |
| Model with hindsight (oracle threshold, not deployable) | Up to ~21 inspections saved per 100 runs at R = 20: the ranking has a little value |

Takeaway: on this data the cost-optimal decision is the simple rule (inspect nothing below R ≈ 18, everything above).
Figure: `results/phase4/cost_curves.png`; table: `results/phase4/cost_table.csv`.

**Dashboard (`app.py`):** pick a cost ratio and compare policies live; individuals/EWMA/CUSUM charts for any sensor
with short- vs long-term sigma; drift tables and the PCA monitor.

## Roadmap
| Phase | Focus | Status |
|---|---|---|
| 1 | Time-ordered split, leakage-safe cleaning pipeline, 3 class-weighted baselines (L1 logistic, random forest, LightGBM), threshold chosen on train only | Done |
| 2 | Tuning with time-series CV (Optuna), class weights vs SMOTE, feature selection (how few sensors are enough?), null check on shuffled labels, bootstrap CIs | Done |
| 3 | SHAP top sensors and trends; drift (KS, PSI, adversarial); time-confound checks; walk-forward retraining; PCA + Hotelling T² / SPE; SPC (p-chart, individuals + Western Electric, EWMA, CUSUM) | Done |
| 4 | Cost-based threshold (missed fail vs false alarm), rolling-rank policy, Streamlit dashboard, 2-page write-up | Done |

## Author and disclosure
Ansh Shah (M.S. NanoEngineering, UC San Diego). The Phase 1–4 code was developed with help from
Claude (Anthropic) under my direction; I ran, reviewed and am extending it.

## Data and credits
The data files are not included in this repo; download them from the UCI link below and place them in `data/`.

SECOM dataset: McCann, M. & Johnston, A. (2008), UCI Machine Learning Repository,
https://doi.org/10.24432/C54305 (CC BY 4.0).
