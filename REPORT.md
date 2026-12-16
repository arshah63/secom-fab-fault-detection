# Fault Detection on Semiconductor Fab Sensor Data: What Works, What Doesn't, and Why

**Ansh Shah** · M.S. NanoEngineering, UC San Diego · December 2026
Public dataset: UCI SECOM (McCann & Johnston, 2008, CC BY 4.0). Code: this repository.

## 1. Problem
A fab logs hundreds of in-line sensor signals per production run, but pass/fail is known only at final test.
The question: **can in-line sensors flag failing runs early enough to act, and is it worth it?**
SECOM has 1,567 runs (Jul 19 – Oct 17, 2008), 590 anonymized sensors and 104 fails (6.6%).

## 2. How the evaluation was kept honest
- **Time-ordered split.** Train on the earliest 70% of runs (1,096; 78 fails), test on the latest 30% (471; 26 fails).
  A fab can only learn from the past.
- **No leakage.** Cleaning (drop sparse, constant and duplicate sensors: 590 → 271), sensor selection and resampling
  are re-fit inside every training fold. Model choices use expanding-window time-series CV inside the training period;
  the test period is scored once.
- **Uncertainty and controls.** 95% bootstrap confidence intervals on every test number; null tests with shuffled
  labels; a timestamp-only baseline; and an honest held-out check for the unsupervised monitor.

## 3. Results
| Phase | Question | Answer |
|---|---|---|
| 1 | How good are simple class-weighted models? | Test ROC-AUC 0.55–0.61. A **random** split would report 0.69–0.75: it overstates by 0.10–0.20 |
| 2 | Do SMOTE, tuning or sensor selection help? | No imbalance method clearly wins. Optuna raised CV ROC-AUC 0.635 → 0.752, but test stayed at 0.606 [0.50, 0.70] |
| 2–3 | Is that CV gain real? | Yes, within Jul–Sep: tuning on shuffled labels reached only 0.56–0.60 (0.55–0.62 when shuffled within weeks); the timestamp alone scores 0.53 on the same folds |
| 3 | Why did it not carry into October? | The process moved: 171 of 271 sensors shifted between periods, and a model separates the periods with ROC-AUC 0.996. Retraining on newer runs did not help (0.62 vs 0.61) |
| 3 | Can a label-free multivariate chart (PCA + Hotelling T² / SPE) catch fails? | No: on held-out runs it flagged 89% of normal runs and its SPE ROC-AUC was 0.49 |
| SPC | What do classic control charts show? | They time process changes well (EWMA/CUSUM caught sensor s129's step on Sep 19–20, a week before the test period; the p-chart flags 3 high-fail days) but single-sensor alarms do not separate good from bad runs |
| 4 | Does any model-based inspection policy save money? | **No.** Below a cost ratio of ~18, inspect nothing; above it, inspect everything. No deployable model policy beat the cheaper of the two |

## 4. Decision analysis (Phase 4)
Each flagged run costs one inspection; each escaped fail costs R inspections. Because SECOM has no cost data,
R is swept from 1 to 100. Break-even between "inspect nothing" and "inspect everything" is R ≈ 18 (471 runs / 26 fails).

- A **score threshold chosen on training data** loses money for R ≥ 20 (e.g. −60 per 100 runs at R = 30): the model's
  scores shifted downward in the test period, so the training threshold flagged too few runs.
- **Flagging the top q% of the last 200 runs** (q chosen on training data) adapts to that shift and roughly halves the
  loss, but still does not beat the simple policy (95% CIs include or sit below zero).
- With **hindsight** (oracle threshold) the same scores would save up to ~21 inspections per 100 runs at R = 20.
  The model's ranking has a little value; turning it into a reliable decision under drift does not.

## 5. What this means for a fab
1. **Validate in time order.** Random cross-validation on process data overstated performance by up to 0.20 ROC-AUC here.
2. **Monitor drift before trusting a model.** Most sensors moved within weeks; models, thresholds and PCA limits frozen
   on one period went stale.
3. **Use SPC for timing, ML for ranking, and costs for the decision.** Control charts flagged *when* the process
   changed; neither they nor the models identified *which* runs failed well enough to beat a simple rule.
4. **Report the boring answer when it is the right one.** On this data, "inspect nothing below R ≈ 18, everything above"
   is the cost-optimal policy.

## 6. Limitations
- Anonymized sensors: no physical interpretation, no spec limits (so no Cpk/Ppk).
- Small test set: 26 fails, so ROC-AUC CIs are about ±0.10 and walk-forward blocks hold ~6 fails each.
- Consecutive runs are not independent; KS p-values are optimistic (the adversarial check does not rely on independence).
- The cost model is a scenario: real inspection and escape costs, and inspection catch rates below 100%, would shift the
  break-even point.

## 7. Reproduce
```bash
pip install -r requirements.txt            # put secom.data and secom_labels.data in data/
cd src
python train_baselines.py --data ../data --out ../results
python phase2.py && python phase3.py && python spc.py && python phase4.py   # defaults read ../data
cd .. && streamlit run app.py              # interactive dashboard
```
*The code was developed with help from Claude (Anthropic) under the author's direction.*
