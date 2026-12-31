"""Generate a SYNTHETIC transactions file that mimics the IEEE-CIS schema and has built-in drift.

Purpose: let you test that the whole pipeline runs (and run the unit tests) before you download
the real data. Results obtained on this file are NOT findings and must never be reported as such.

Built-in drift (gradual, between day 60 and day 150):
  * the fraud pattern moves from one set of features (V1, product C, C1, D1) to another
    (V5, 'anonymous.com' e-mail, large amounts)  -> concept drift
  * amounts get larger and the 'anonymous.com' domain becomes more common  -> covariate drift
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(n=60_000, days=180, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, days * 86400, n)).astype("int64") + 86400
    day = (t - 86400) / 86400
    lam = np.clip((day - 60) / 90, 0, 1)

    amt = np.exp(rng.normal(3.8 + 0.5 * lam, 1.1)).astype("float32")
    prod = rng.choice(list("WCHSR"), n, p=[0.6, 0.1, 0.1, 0.1, 0.1])
    card4 = rng.choice(["visa", "mastercard", "discover", "american express"], n, p=[.65, .3, .03, .02])
    email = rng.choice(["gmail.com", "yahoo.com", "hotmail.com", "outlook.com"], n)
    email = np.where(rng.random(n) < 0.02 + 0.10 * lam, "anonymous.com", email)
    C = {f"C{i}": rng.poisson(1.5 + 0.5 * i + 0.8 * lam, n).astype("float32") for i in range(1, 5)}
    D1 = rng.exponential(60, n).astype("float32")
    D1[rng.random(n) < 0.3] = np.nan
    D2 = rng.exponential(90, n).astype("float32")
    D2[rng.random(n) < 0.5] = np.nan
    V = {f"V{i}": rng.normal(0, 1, n).astype("float32") for i in range(1, 21)}
    for k in V:
        V[k][rng.random(n) < 0.1] = np.nan

    d1 = np.nan_to_num(D1, nan=60.0)
    v = {k: np.nan_to_num(a) for k, a in V.items()}
    z_old = 0.9 * v["V1"] + 0.8 * (prod == "C") + 0.5 * np.log1p(C["C1"]) - 0.6 * d1 / 100
    z_new = 0.9 * v["V5"] + 1.0 * (email == "anonymous.com") + 0.7 * (amt > 200) - 0.4 * v["V1"]
    z = 2.5 * ((1 - lam) * z_old + lam * z_new)           # scale -> clearer fraud signal
    lo, hi = -15.0, 5.0                                   # bisection for ~3.5% overall fraud rate
    for _ in range(60):
        b = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + b)))).mean() > 0.035:
            hi = b
        else:
            lo = b
    y = (rng.random(n) < 1 / (1 + np.exp(-(z + b)))).astype("int8")

    return pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n), "isFraud": y, "TransactionDT": t,
        "TransactionAmt": amt, "ProductCD": prod, "card1": rng.integers(1000, 18000, n),
        "card4": card4, "P_emaildomain": email, **C, "D1": D1, "D2": D2, **V})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/synthetic")
    ap.add_argument("--n", type=int, default=60_000)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = generate(a.n)
    df.to_csv(out / "train_transaction.csv", index=False)
    print(f"Wrote {len(df):,} synthetic rows to {out/'train_transaction.csv'} "
          f"(fraud rate {df.isFraud.mean():.2%}). Synthetic data - not for reporting results.")
