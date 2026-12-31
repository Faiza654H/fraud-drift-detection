"""Replaying history month by month under different model-update (retraining) policies.

Everything is *causal*: the model used to score window t is trained only on windows that ended
before t (minus an optional label delay, because real fraud labels arrive late via chargebacks).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .drift import psi
from sklearn.metrics import average_precision_score

from .metrics import evaluate
from .models import predict, train_model


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str                  # 'static' | 'periodic' | 'drift' | 'perf'
    every: int = 1             # periodic: retrain every N windows
    window: str = "expanding"  # 'expanding' (all history) | 'sliding' (last ``size`` windows)
    size: int = 2
    psi_thresh: float = 0.25   # drift: retrain when score-PSI of the previous window exceeds this
    perf_drop: float = 0.30    # perf: retrain when PR-AUC on the latest labelled window falls this much (relative)


def default_policies():
    return [
        Policy("static", "static"),
        Policy("periodic_1m_expanding", "periodic", every=1),
        Policy("periodic_2m_expanding", "periodic", every=2),
        Policy("periodic_3m_expanding", "periodic", every=3),
        Policy("periodic_1m_sliding2", "periodic", every=1, window="sliding", size=2),
        Policy("drift_psi0.10", "drift", psi_thresh=0.10),
        Policy("drift_psi0.25", "drift", psi_thresh=0.25),
        Policy("perf_drop30pct", "perf", perf_drop=0.30),
    ]


def simulate(X, y, meta, policy: Policy, init_windows: int, model_kind="gbm", cache=None,
             label_delay=0, alert_rate=0.01, fast=False, seed=42) -> pd.DataFrame:
    """Evaluate ``policy`` on every window from ``init_windows`` to the end of the data."""
    if init_windows <= label_delay:
        raise ValueError("init_windows must be larger than label_delay")
    cache = {} if cache is None else cache
    W = meta["window"].values
    amt = meta["amt"].values
    last = int(W.max())

    def train_for(t):
        upto = t - 1 - label_delay                     # newest window whose labels are known
        start = 0 if policy.window == "expanding" else max(0, upto - policy.size + 1)
        assert upto < t, "leakage guard: training data must precede the evaluation window"
        key = (model_kind, start, upto)
        if key not in cache:
            idx = np.where((W >= start) & (W <= upto))[0]
            cache[key] = train_model(X, y, idx, model_kind, alert_rate, seed=seed, fast=fast)
        return cache[key], start, upto

    current, start, upto = train_for(init_windows)
    n_retrains, rows = 0, []
    for t in range(init_windows, last + 1):
        retrain, psi_val = False, np.nan
        if t > init_windows:
            if policy.kind == "periodic":
                retrain = (t - init_windows) % policy.every == 0
            elif policy.kind == "drift":
                prev = np.where(W == t - 1)[0]          # label-free check on the latest window
                psi_val = psi(current.ref_scores, predict(current, X.iloc[prev]))
                retrain = bool(psi_val > policy.psi_thresh)
            elif policy.kind == "perf":
                # label-based check: PR-AUC on the newest window whose labels are already known
                known = np.where(W == t - 1 - label_delay)[0]
                if len(known) and y[known].sum() > 0 and current.ref_pr_auc == current.ref_pr_auc:
                    ap = average_precision_score(y[known], predict(current, X.iloc[known]))
                    psi_val = ap                      # stored in the trigger_value column as the observed AP
                    retrain = bool(ap < (1 - policy.perf_drop) * current.ref_pr_auc)
        if retrain:
            current, start, upto = train_for(t)
            n_retrains += 1
        cur = np.where(W == t)[0]
        p = predict(current, X.iloc[cur])
        m = evaluate(y[cur], p, amt[cur], current.threshold, alert_rate)
        rows.append({"policy": policy.name, "model": model_kind, "window": t,
                     "retrained": retrain, "n_retrains": n_retrains, "trigger_value": psi_val,
                     "train_start": start, "train_end": upto, "n_train": current.n_train, **m})
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Average performance over the evaluation windows plus the retraining 'cost' of each policy."""
    out = []
    for name, g in results.groupby("policy", sort=False):
        events = g[(g["retrained"]) | (g["window"] == g["window"].min())]
        out.append({
            "policy": name,
            "mean_pr_auc": g["pr_auc"].mean(),
            "last_window_pr_auc": g.sort_values("window")["pr_auc"].iloc[-1],
            "mean_recall_at_1pct": g["recall_at_alert"].mean(),
            "mean_amount_recall": g["amount_recall_at_alert"].mean(),
            "retrains": int(g["n_retrains"].max()),
            "training_rows_used": int(events["n_train"].sum()),
        })
    return pd.DataFrame(out)
