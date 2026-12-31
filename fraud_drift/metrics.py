"""Metrics suited to rare-event problems. Plain accuracy is useless when 96.5% of rows are legit."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

METRIC_COLS = ["n", "fraud_rate", "pr_auc", "roc_auc", "recall_at_alert", "precision_at_alert",
               "amount_recall_at_alert", "fixed_alert_rate", "fixed_recall", "fixed_precision"]


def evaluate(y, p, amt, threshold, alert_rate=0.01) -> dict:
    """Score one evaluation window.

    Ranking metrics (threshold-free):
      pr_auc  : area under precision-recall curve (the headline metric for rare fraud)
      roc_auc : for reference only (it looks optimistic under heavy imbalance)
    Operational metrics with an 'alert budget' (analysts can only review the top ``alert_rate``):
      recall_at_alert / precision_at_alert / amount_recall_at_alert (share of fraud *money* caught)
    Fixed-threshold metrics (threshold frozen when the model was trained):
      fixed_alert_rate : how many transactions the frozen threshold flags now. If this drifts far
                         from ``alert_rate`` the score distribution has shifted.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    amt = np.asarray(amt, dtype=float)
    n, pos = len(y), int(y.sum())
    out = {k: np.nan for k in METRIC_COLS}
    out["n"] = n
    out["fraud_rate"] = pos / n if n else np.nan
    if n == 0 or pos == 0 or pos == n:
        return out
    out["pr_auc"] = average_precision_score(y, p)
    out["roc_auc"] = roc_auc_score(y, p)

    k = max(1, int(np.ceil(alert_rate * n)))
    top = np.argsort(-p, kind="mergesort")[:k]
    hit = y[top] == 1
    out["recall_at_alert"] = hit.sum() / pos
    out["precision_at_alert"] = hit.sum() / k
    out["amount_recall_at_alert"] = amt[top][hit].sum() / amt[y == 1].sum()

    flag = p >= threshold
    nf = int(flag.sum())
    tp = int((y[flag] == 1).sum())
    out["fixed_alert_rate"] = nf / n
    out["fixed_recall"] = tp / pos
    out["fixed_precision"] = tp / nf if nf else np.nan
    return out
