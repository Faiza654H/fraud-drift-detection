import numpy as np
import pandas as pd

from fraud_drift.drift import psi
from fraud_drift.metrics import evaluate
from fraud_drift.policies import Policy, simulate
from fraud_drift.features import build_features
from make_synthetic import generate


def test_psi_identical_is_near_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20000)
    assert psi(a, rng.normal(0, 1, 20000)) < 0.02
    assert psi(a, rng.normal(1.5, 1, 20000)) > 0.5


def test_metrics_perfect_and_random_scores():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    amt = rng.uniform(1, 100, 5000)
    perfect = evaluate(y, y + rng.random(5000) * 0.01, amt, 0.5, alert_rate=0.05)
    assert perfect["pr_auc"] > 0.99 and perfect["recall_at_alert"] > 0.95
    rand = evaluate(y, rng.random(5000), amt, 0.9)
    assert rand["pr_auc"] < 0.15


def test_no_leakage_and_causal_training_windows():
    df = generate(n=12000, seed=1)
    X, y, meta = build_features(df, n_ref_windows=2)
    assert "TransactionDT" not in X.columns and "isFraud" not in X.columns
    for delay in (0, 1):
        res = simulate(X, y, meta, Policy("p", "periodic", every=1), init_windows=2 + delay,
                       model_kind="logreg", label_delay=delay, fast=True)
        assert (res["train_end"] < res["window"]).all()
        assert (res["train_end"] <= res["window"] - 1 - delay).all()


def test_pipeline_smoke(tmp_path):
    from make_synthetic import generate
    from run_pipeline import main
    data = tmp_path / "d"
    data.mkdir()
    generate(n=15000, seed=3).to_csv(data / "train_transaction.csv", index=False)
    out = tmp_path / "out"
    main(["--data-dir", str(data), "--out-dir", str(out), "--fast", "--skip-shap"])
    for f in ["SUMMARY.md", "policy_summary.csv", "drift_summary.csv", "figures/07_policies_pr_auc.png"]:
        assert (out / f).exists(), f
