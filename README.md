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
**Colab:** upload `SECOM_Fault_Detection_Phase1.ipynb` to colab.research.google.com, then Runtime > Run all.
It asks you to upload `secom.data` and `secom_labels.data`.

**Terminal:**
```bash
python3 -m venv .venv && source .venv/bin/activate   # optional, keeps packages separate
pip install -r requirements.txt
# put secom.data and secom_labels.data in data/
cd src && python train_baselines.py --data ../data --out ../results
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

## Roadmap (about 4–5 weeks)
| Phase | Focus | Status |
|---|---|---|
| 1 | Time-ordered split, leakage-safe cleaning pipeline, 3 class-weighted baselines (L1 logistic, random forest, LightGBM), threshold chosen on train only | Code ready, needs real data |
| 2 | Tuning with time-series CV (Optuna), class weights vs SMOTE, feature selection (how few sensors are enough?), random-vs-time split gap | To do |
| 3 | Process view: SHAP top sensors and their trends, PCA + Hotelling T² / SPE multivariate control chart (unsupervised), drift between train and test periods | To do |
| 4 | Cost-based threshold (missed fail vs false alarm), Streamlit dashboard, 2-page write-up | To do |

## Author and disclosure
Ansh Shah (M.S. NanoEngineering, UC San Diego). The Phase 1 code was developed with help from
Claude (Anthropic) under my direction; I ran, reviewed and am extending it.

## Data and credits
The data files are not included in this repo; download them from the UCI link below and place them in `data/`.

SECOM dataset: McCann, M. & Johnston, A. (2008), UCI Machine Learning Repository,
https://doi.org/10.24432/C54305 (CC BY 4.0).
