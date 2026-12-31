"""End-to-end experiment: load -> features -> baselines -> decay -> drift -> policies -> report.

Example (real data, laptop-friendly):
    python run_pipeline.py --data-dir data/raw --sample-frac 0.4 --fast
Example (smoke test on synthetic data):
    python make_synthetic.py && python run_pipeline.py --data-dir data/synthetic --out-dir results_synthetic --fast
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from fraud_drift import drift, explain, plots
from fraud_drift.data import load_transactions
from fraud_drift.features import build_features
from fraud_drift.policies import default_policies, simulate, summarise
from fraud_drift.models import train_model
import numpy as np


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df.itertuples(index=False):   # itertuples keeps each column's own type
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--sample-frac", type=float, default=1.0, help="fraction of rows to load (RAM saver)")
    ap.add_argument("--window-days", type=int, default=30)
    ap.add_argument("--init-windows", type=int, default=2, help="windows used for the first training")
    ap.add_argument("--label-delay", type=int, default=0, help="windows before fraud labels become known")
    ap.add_argument("--alert-rate", type=float, default=0.01)
    ap.add_argument("--use-identity", action="store_true", help="also merge train_identity.csv")
    ap.add_argument("--fast", action="store_true", help="fewer trees: quick but slightly weaker models")
    ap.add_argument("--skip-shap", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    out = Path(a.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[1/7] Loading data ...")
    df = load_transactions(a.data_dir, a.sample_frac, a.seed, a.use_identity)
    X, y, meta = build_features(df, a.window_days, n_ref_windows=a.init_windows)
    del df
    W = meta["window"].values
    print(f"      {len(X):,} rows, {X.shape[1]} features, {W.max()+1} windows, fraud rate {y.mean():.2%}")

    print("[2/7] Data overview ...")
    eda = (meta.assign(y=y).groupby("window")
           .agg(n=("y", "size"), fraud_rate=("y", "mean"), mean_amount=("amt", "mean")).reset_index())
    eda.to_csv(out / "data_overview.csv", index=False)
    plots.plot_eda(eda, out / "figures" / "01_data_overview.png")

    print("[3/7] Baselines + static-model decay ...")
    cache, base = {}, []
    static = default_policies()[0]
    for kind in ["logreg", "gbm"]:
        base.append(simulate(X, y, meta, static, a.init_windows, kind, cache,
                             a.label_delay, a.alert_rate, a.fast, a.seed))
    base = pd.concat(base, ignore_index=True)
    base.to_csv(out / "baseline_decay.csv", index=False)
    plots.plot_decay(base, out / "figures" / "02_static_decay_pr_auc.png", "pr_auc")
    plots.plot_decay(base, out / "figures" / "03_static_decay_recall_at_alert.png", "recall_at_alert",
                     "Static model: recall at 1% alert budget")

    print("[4/7] Drift analysis ...")
    init_idx = np.where(W < a.init_windows)[0]
    tm0 = train_model(X, y, init_idx, "gbm", a.alert_rate, seed=a.seed, fast=a.fast)
    imp = explain.importance_table(tm0, X, y, init_idx, a.seed)
    imp.to_csv(out / "feature_importance.csv", index=False)
    plots.plot_importance(imp, out / "figures" / "04_feature_importance.png")
    top = imp["feature"].head(15).tolist()
    drift_df, psi_tab = drift.window_drift_summary(X, y, meta, a.init_windows, top)
    drift_df.to_csv(out / "drift_summary.csv", index=False)
    psi_tab.to_csv(out / "feature_psi_top15.csv")
    plots.plot_psi_heatmap(psi_tab, out / "figures" / "05_feature_psi_heatmap.png")
    plots.plot_adv_auc(drift_df, out / "figures" / "06_adversarial_auc.png")

    print("[5/7] Comparing retraining policies ...")
    allres = []
    for pol in default_policies():
        print(f"      policy: {pol.name}")
        allres.append(simulate(X, y, meta, pol, a.init_windows, "gbm", cache,
                               a.label_delay, a.alert_rate, a.fast, a.seed))
    res = pd.concat(allres, ignore_index=True)
    summ = summarise(res)
    res.to_csv(out / "policy_results.csv", index=False)
    summ.to_csv(out / "policy_summary.csv", index=False)
    plots.plot_policies(res, out / "figures" / "07_policies_pr_auc.png", "pr_auc")
    plots.plot_tradeoff(summ, out / "figures" / "08_cost_vs_benefit.png")
    plots.plot_alert_rate(res, out / "figures" / "09_frozen_threshold_alert_rate.png", a.alert_rate)

    print("[6/7] Explainability ...")
    if not a.skip_shap:
        explain.shap_summary(tm0, X, init_idx, out / "figures" / "10_shap_summary.png", seed=a.seed)

    print("[7/7] Writing summary ...")
    cfg = {**vars(a), "rows": int(len(X)), "n_features": int(X.shape[1]),
           "n_windows": int(W.max() + 1), "runtime_sec": round(time.time() - t0, 1)}
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    stat = base.pivot(index="window", columns="model", values="pr_auc").reset_index()
    text = ["# Auto-generated results (from YOUR run)\n",
            f"Config: sample_frac={a.sample_frac}, window_days={a.window_days}, init_windows={a.init_windows}, "
            f"label_delay={a.label_delay}, fast={a.fast}\n",
            "## Data overview\n", md_table(eda), "\n## Static model PR-AUC by window\n", md_table(stat),
            "\n## Drift summary\n", md_table(drift_df),
            "\n## Retraining policies\n", md_table(summ), "\n"]
    (out / "SUMMARY.md").write_text("\n".join(text))
    print(f"Done in {time.time()-t0:.0f}s. See {out}/SUMMARY.md and {out}/figures/")


if __name__ == "__main__":
    main()
