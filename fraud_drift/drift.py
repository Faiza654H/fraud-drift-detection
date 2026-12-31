"""Quantifying drift: PSI per feature, label drift, and 'adversarial validation'."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def psi(expected, actual, bins=10, eps=1e-4) -> float:
    """Population Stability Index between a reference and a current sample.

    Rule of thumb used in industry: <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift.
    Bin edges are quantiles of the *reference* sample, so each reference bin holds ~10% of data.
    """
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    if len(e) < 50 or len(a) < 50:
        return np.nan
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                      # (almost) constant feature
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.clip(np.histogram(e, edges)[0] / len(e), eps, None)
    pa = np.clip(np.histogram(a, edges)[0] / len(a), eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def feature_psi_table(X: pd.DataFrame, windows: np.ndarray, ref_windows: int,
                      features, max_ref=50_000, seed=0) -> pd.DataFrame:
    """PSI of each feature in every later window versus the reference (first) windows."""
    rng = np.random.default_rng(seed)
    ref_idx = np.where(windows < ref_windows)[0]
    if len(ref_idx) > max_ref:
        ref_idx = rng.choice(ref_idx, max_ref, replace=False)
    table = {}
    for t in sorted(set(windows[windows >= ref_windows])):
        cur_idx = np.where(windows == t)[0]
        table[t] = [psi(X.iloc[ref_idx][f], X.iloc[cur_idx][f]) for f in features]
    return pd.DataFrame(table, index=list(features))


def adversarial_auc(X: pd.DataFrame, ref_idx, cur_idx, seed=0, max_n=20_000) -> float:
    """Can a classifier tell 'old' rows from 'new' rows? AUC 0.5 = no drift, ->1.0 = large drift.

    This is a label-free, multivariate drift measure (it catches changes in feature
    *combinations* that per-feature PSI misses).
    """
    rng = np.random.default_rng(seed)
    ref_idx = rng.choice(ref_idx, min(max_n, len(ref_idx)), replace=False)
    cur_idx = rng.choice(cur_idx, min(max_n, len(cur_idx)), replace=False)
    Xa = pd.concat([X.iloc[ref_idx], X.iloc[cur_idx]], ignore_index=True)
    ya = np.r_[np.zeros(len(ref_idx)), np.ones(len(cur_idx))]
    Xtr, Xte, ytr, yte = train_test_split(Xa, ya, test_size=0.3, stratify=ya, random_state=seed)
    clf = HistGradientBoostingClassifier(max_iter=60, random_state=seed).fit(Xtr, ytr)
    return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))


def window_drift_summary(X, y, meta, init_windows, psi_features) -> pd.DataFrame:
    """One row per window: size, fraud rate (label drift), amount level, PSI shares, adversarial AUC."""
    W = meta["window"].values
    psi_tab = feature_psi_table(X, W, init_windows, psi_features)
    ref_idx = np.where(W < init_windows)[0]
    rows = []
    for t in sorted(set(W)):
        idx = np.where(W == t)[0]
        row = {"window": t, "n": len(idx), "fraud_rate": float(y[idx].mean()),
               "mean_amount": float(meta["amt"].values[idx].mean())}
        if t >= init_windows:
            col = psi_tab[t].dropna()
            row["share_psi_gt_0.1"] = float((col > 0.1).mean())
            row["share_psi_gt_0.25"] = float((col > 0.25).mean())
            row["adversarial_auc"] = adversarial_auc(X, ref_idx, idx)
        rows.append(row)
    return pd.DataFrame(rows), psi_tab
