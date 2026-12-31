"""Loading the IEEE-CIS Fraud Detection transaction data in a laptop-friendly way."""
from pathlib import Path

import numpy as np
import pandas as pd


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Shrink numeric columns (float64 -> float32, int64 -> smallest int) to save RAM."""
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    for c in df.select_dtypes("int64").columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def load_transactions(data_dir, sample_frac=1.0, seed=42, use_identity=False,
                      chunksize=100_000) -> pd.DataFrame:
    """Read train_transaction.csv in chunks, downcasting each chunk as it arrives.

    Reading in chunks keeps peak memory far below a plain ``pd.read_csv`` (the raw file expands
    to roughly 2 GB as float64). ``sample_frac < 1`` keeps a random fraction of rows, which keeps
    the time distribution intact because the sampling is independent of time.
    """
    data_dir = Path(data_dir)
    path = data_dir / "train_transaction.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the IEEE-CIS Fraud Detection data from Kaggle "
            "(see README) or generate synthetic data with make_synthetic.py."
        )
    rng = np.random.default_rng(seed)
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        if sample_frac < 1.0:
            chunk = chunk[rng.random(len(chunk)) < sample_frac]
        parts.append(_downcast(chunk))
    df = pd.concat(parts, ignore_index=True)

    if use_identity:
        ipath = data_dir / "train_identity.csv"
        if ipath.exists():
            ident = _downcast(pd.read_csv(ipath))
            df = df.merge(ident, on="TransactionID", how="left")
        else:
            print(f"[warn] {ipath} not found; continuing without identity features.")
    return df.sort_values("TransactionDT").reset_index(drop=True)
