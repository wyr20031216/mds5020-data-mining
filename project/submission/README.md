# MDS5020 Individual Project — Submission

Student: 王一冉 (SID: 226040191)

## Subtask 1 — Overall Ranking Model (ROC-AUC)

- **Reported metric (1a):** Mean 5-fold stratified cross-validation ROC-AUC on the
  training set: **0.8033 ± 0.0074**
- Model: XGBoost (n_estimators=400, max_depth=3, learning_rate=0.05,
  min_child_weight=5, reg_lambda=5, subsample=0.8, colsample_bytree=0.8),
  trained on `bank_marketing_train.csv` only.
- **File (1b):** `bank_marketing_test_scores.csv` — 8,000 continuous scores
  (predicted probability of y = 'yes'), one row per test client, no header.

## Subtask 2 — Budget-Constrained Profit Maximization

- Cost-benefit matrix: contact cost **$20** per targeted client; subscription
  benefit **$80** per successful subscription; no contact → $0.
  Break-even probability p* = 20/80 = **0.25**.
- Strategy: rank all 8,000 test clients by predicted probability and target the
  **top 1,200 clients (15% budget cap)**. Out-of-fold analysis shows the marginal
  expected profit is still positive at the 15% rank (realized conversion 26.7% >
  25% break-even) and turns negative beyond ~16%, so the budget cap coincides
  with the profit-maximizing cutoff.
- **Reported metric (2a):** Mean total expected profit from 5-fold CV (top-15%
  targeting per validation fold), scaled to 8,000 clients: **$31,030**
  (mean expected profit per client $3.8787 × 8,000).
- **File (2b):** `bank_marketing_test_targets.csv` — 8,000 binary decisions
  (1 = target, 0 = do not target), no header. Sum of 1s = **1,200**
  (budget constraint respected, ≤ 1,200).

## Integrity & Reproducibility

- No external data resources were used (Section IV.1 of the project description).
- All model selection, hyper-parameter tuning, and threshold/cutoff decisions
  used out-of-fold predictions from StratifiedKFold(n_splits=5, shuffle=True,
  random_state=42) only; the test set was never involved in any decision
  (no data leakage).
- Environment: Python 3.12, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0.
- Runnable Python code is available and can be submitted within 24 hours upon
  request (Section IV.3).
