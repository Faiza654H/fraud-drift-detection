# Methodology

## 1. Problem framing
Binary classification (`isFraud`) on card-not-present transactions, evaluated **over time**. The research question is
not "how good is the model?" but "how does model quality change as the data moves away from the training period,
and which update policy gives the best accuracy per unit of compute?"

## 2. Data
IEEE-CIS Fraud Detection `train_transaction.csv`: ≈590K rows, ≈3.5% fraud, `TransactionDT` is seconds since a
reference point and spans ≈6 months. Optional `train_identity.csv` (device/browser fields) is joined with `--use-identity`.
Loading is chunked and downcast to float32 to fit a laptop. `--sample-frac` keeps a random fraction of rows
(independent of time, so the time distribution is preserved).

## 3. Windows
Rows are bucketed into consecutive 30-day windows. A tiny last window is merged into the previous one. The first
`--init-windows` windows (default 2) form the initial training period; every later window is an evaluation window.

## 4. Features and leakage control
* Excluded: `isFraud`, `TransactionID`, **`TransactionDT`** (would allow time memorisation).
* Added: relative hour of day, relative day of week, `log(amount)`.
* Text columns → integer category codes. The vocabulary is built on all data (it contains no labels; unseen categories
  at deployment would simply be missing, a documented simplification).
* Columns with >90% missing are dropped using **only the initial windows**.

## 5. Models
* **Baseline:** logistic regression (median imputation, scaling, capped class weight).
* **Main:** gradient-boosted trees (LightGBM; falls back to scikit-learn's HistGradientBoosting if LightGBM is missing).
  Class imbalance is handled with a capped positive-class weight (≤10).
* The newest 15% (by time) of every training slice is **held out**: it sets the alert threshold (score at which the
  top 1% is flagged) and stores reference scores / reference PR-AUC for the drift and performance triggers.

## 6. Metrics
| Metric | Meaning |
|---|---|
| PR-AUC | Ranking quality for rare positives (headline metric). |
| ROC-AUC | Reported for reference; optimistic under imbalance. |
| Recall / precision @ 1% alert budget | What an analyst team reviewing the top 1% would achieve. |
| Amount-weighted recall @ 1% | Share of fraudulent *money* caught. |
| Frozen-threshold alert rate | Share flagged by the threshold fixed at training time; drift in this number signals score shift. |

## 7. Drift diagnostics
* **Label drift:** fraud rate per window.
* **Covariate drift:** Population Stability Index per feature vs. the initial windows (bins from reference quantiles);
  rule of thumb <0.1 stable, 0.1–0.25 moderate, >0.25 major.
* **Multivariate drift:** *adversarial validation*, a classifier that tries to tell reference rows from window-*t* rows;
  AUC 0.5 means indistinguishable, near 1.0 means strong drift.
* **Concept drift** (a change in P(fraud | features)) cannot be seen without labels. It shows up as lost performance.

## 8. Update policies (the experiment)
Replay windows in order. The model scoring window *t* may only use windows ≤ *t − 1 − label_delay*.

| Policy | Rule |
|---|---|
| `static` | Train once, never update. |
| `periodic_{1,2,3}m_expanding` | Retrain every 1/2/3 windows on all history. |
| `periodic_1m_sliding2` | Retrain every window on only the last 2 windows (forgets old patterns). |
| `drift_psi0.10`, `drift_psi0.25` | Retrain when the PSI of model scores on the previous window vs. the reference exceeds the threshold (label-free). |
| `perf_drop30pct` | Retrain when PR-AUC on the latest *labelled* window drops ≥30% below the model's held-out PR-AUC (needs labels). |

Cost proxy = total training rows used. Models are cached by (start, end) window so identical fits are shared.

## 9. Correctness checks (see `tests/`)
PSI is ≈0 for identical samples and large under a shift; metrics give ≈1 for perfect scores and chance level for
random ones; a test asserts that **every model's training data ends before its evaluation window**; an end-to-end
smoke test runs the whole pipeline on synthetic data.

## 10. Threats to validity
* ≈4 evaluation windows: results are indicative, not statistically conclusive. Repeat with other window sizes/seeds.
* One dataset, one fraud type (e-commerce); drift speed will differ elsewhere.
* Fixed hyper-parameters; per-window tuning might change the ranking of policies.
* Real labels arrive with a delay and are partially missing. `--label-delay` is a simple approximation.
