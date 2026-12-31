"""Model factory and a small wrapper that remembers the alert threshold and a score reference."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TrainedModel:
    model: object
    features: list
    threshold: float          # score cut-off that gave the target alert rate on held-out data
    ref_scores: np.ndarray    # model scores on that held-out (most recent) slice of training data
    n_train: int
    kind: str
    ref_pr_auc: float = float('nan')   # PR-AUC on the held-out slice (performance reference)


def make_model(kind: str, seed: int = 42, fast: bool = False, pos_weight: float = 1.0):
    if kind == "logreg":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, class_weight={0: 1.0, 1: pos_weight})),
        ])
    if kind == "gbm":
        try:  # preferred: LightGBM
            from lightgbm import LGBMClassifier
            return LGBMClassifier(
                n_estimators=150 if fast else 500, learning_rate=0.05, num_leaves=63,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, min_child_samples=50,
                scale_pos_weight=pos_weight, random_state=seed, n_jobs=-1, verbose=-1)
        except ImportError:  # fallback so the pipeline still runs without LightGBM
            return HistGradientBoostingClassifier(
                max_iter=100 if fast else 300, learning_rate=0.1, max_leaf_nodes=31,
                class_weight={0: 1.0, 1: pos_weight}, random_state=seed)
    raise ValueError(f"unknown model kind: {kind}")


def train_model(X, y, idx, kind="gbm", alert_rate=0.01, val_frac=0.15, seed=42, fast=False):
    """Train on rows ``idx`` (time-ordered).

    The most recent ``val_frac`` of those rows is held out (never trained on). It is used to
    (a) pick the alert threshold and (b) store reference scores for score-drift detection.
    """
    idx = np.sort(np.asarray(idx))
    split = int(len(idx) * (1 - val_frac))
    fit_idx, val_idx = idx[:split], idx[split:]
    yf = y[fit_idx]
    pos, neg = int(yf.sum()), int(len(yf) - yf.sum())
    if pos == 0 or neg == 0:
        raise ValueError("training slice must contain both classes")
    pos_weight = float(min(neg / pos, 10.0))        # capped class weighting for imbalance
    model = make_model(kind, seed=seed, fast=fast, pos_weight=pos_weight)
    model.fit(X.iloc[fit_idx], yf)
    ref_scores = model.predict_proba(X.iloc[val_idx])[:, 1]
    threshold = float(np.quantile(ref_scores, 1 - alert_rate))
    ref_ap = float(average_precision_score(y[val_idx], ref_scores)) if y[val_idx].sum() > 0 else float('nan')
    return TrainedModel(model, list(X.columns), threshold, ref_scores, len(idx), kind, ref_ap)


def predict(tm: TrainedModel, Xpart) -> np.ndarray:
    return tm.model.predict_proba(Xpart[tm.features])[:, 1]
