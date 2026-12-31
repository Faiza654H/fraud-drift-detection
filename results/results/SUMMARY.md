# Auto-generated results (from YOUR run)

Config: sample_frac=0.1, window_days=30, init_windows=2, label_delay=0, fast=True

## Data overview

| window | n | fraud_rate | mean_amount |
|---|---|---|---|
| 0 | 13295 | 0.0240 | 130.6535 |
| 1 | 8874 | 0.0419 | 136.6697 |
| 2 | 9189 | 0.0416 | 141.8177 |
| 3 | 9895 | 0.0391 | 138.1989 |
| 4 | 8528 | 0.0403 | 139.9417 |
| 5 | 9186 | 0.0391 | 140.1588 |

## Static model PR-AUC by window

| window | gbm | logreg |
|---|---|---|
| 2 | 0.5077 | 0.3179 |
| 3 | 0.4956 | 0.3043 |
| 4 | 0.4641 | 0.2981 |
| 5 | 0.5051 | 0.2607 |

## Drift summary

| window | n | fraud_rate | mean_amount | share_psi_gt_0.1 | share_psi_gt_0.25 | adversarial_auc |
|---|---|---|---|---|---|---|
| 0 | 13295 | 0.0240 | 130.6535 | nan | nan | nan |
| 1 | 8874 | 0.0419 | 136.6697 | nan | nan | nan |
| 2 | 9189 | 0.0416 | 141.8177 | 0.0000 | 0.0000 | 0.7742 |
| 3 | 9895 | 0.0391 | 138.1989 | 0.0667 | 0.0000 | 0.9171 |
| 4 | 8528 | 0.0403 | 139.9417 | 0.0000 | 0.0000 | 0.9139 |
| 5 | 9186 | 0.0391 | 140.1588 | 0.0667 | 0.0000 | 0.9220 |

## Retraining policies

| policy | mean_pr_auc | last_window_pr_auc | mean_recall_at_1pct | mean_amount_recall | retrains | training_rows_used |
|---|---|---|---|---|---|---|
| static | 0.4931 | 0.5051 | 0.2321 | 0.1190 | 0 | 22169 |
| periodic_1m_expanding | 0.5148 | 0.5461 | 0.2288 | 0.1172 | 3 | 144561 |
| periodic_2m_expanding | 0.5017 | 0.5205 | 0.2306 | 0.1190 | 1 | 63422 |
| periodic_3m_expanding | 0.5034 | 0.5461 | 0.2321 | 0.1166 | 1 | 71950 |
| periodic_1m_sliding2 | 0.5084 | 0.5505 | 0.2305 | 0.1203 | 3 | 77739 |
| drift_psi0.10 | 0.4931 | 0.5051 | 0.2321 | 0.1190 | 0 | 22169 |
| drift_psi0.25 | 0.4931 | 0.5051 | 0.2321 | 0.1190 | 0 | 22169 |
| perf_drop30pct | 0.4931 | 0.5051 | 0.2321 | 0.1190 | 0 | 22169 |

