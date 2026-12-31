"""Turning raw transactions into model features plus a 'time window' for every row."""
import numpy as np
import pandas as pd

DROP_COLS = ["isFraud", "TransactionID", "TransactionDT"]  # never used as features


def assign_windows(dt: pd.Series, window_days: int = 30) -> np.ndarray:
    """Bucket transactions into consecutive windows of ``window_days`` days.

    A very small final window (< half the typical size) is merged into the previous one so that
    evaluation is never done on a handful of rows.
    """
    t = dt.astype("int64")
    w = (t - t.min()) // (window_days * 86400)
    counts = w.value_counts().sort_index()
    if len(counts) > 2 and counts.iloc[-1] < 0.5 * counts.iloc[:-1].median():
        w = w.clip(upper=counts.index[-2])
    return w.astype(int).values


def build_features(df: pd.DataFrame, window_days: int = 30, missing_thresh: float = 0.9,
                   n_ref_windows: int = 2):
    """Return (X, y, meta).

    * X    : float32 feature matrix. Text columns become integer category codes (NaN if unknown).
    * y    : fraud labels.
    * meta : per-row TransactionDT, amount and the ``window`` index (used for splits/evaluation).

    Leakage notes: ``TransactionDT`` itself is NOT a feature (it would let the model memorise
    time). Columns that are >``missing_thresh`` missing are dropped using only the first
    ``n_ref_windows`` windows, so no information from the future decides which columns we keep.
    """
    df = df.sort_values("TransactionDT").reset_index(drop=True)
    meta = pd.DataFrame({
        "TransactionDT": df["TransactionDT"].astype("int64"),
        "amt": df["TransactionAmt"].astype("float32"),
        "window": assign_windows(df["TransactionDT"], window_days),
    })
    y = df["isFraud"].astype("int8").values
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()

    dt = df["TransactionDT"].astype("int64")
    X["hour"] = ((dt // 3600) % 24).astype("float32")      # relative hour of day
    X["dow"] = ((dt // 86400) % 7).astype("float32")       # relative day of week
    X["log_amt"] = np.log1p(X["TransactionAmt"].astype("float32"))

    for c in X.columns:                                     # text -> integer codes
        if not pd.api.types.is_numeric_dtype(X[c]):
            codes = pd.Categorical(X[c]).codes.astype("float32")
            codes[codes < 0] = np.nan
            X[c] = codes

    ref_mask = meta["window"].values < n_ref_windows
    miss = X[ref_mask].isna().mean()
    X = X[miss[miss <= missing_thresh].index.tolist()].astype("float32")
    return X, y, meta
