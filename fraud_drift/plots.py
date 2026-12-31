"""All figures. Saved as PNG at 150 dpi so they are sharp on GitHub."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path):
    for ax in fig.axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_eda(eda, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(eda["window"], eda["fraud_rate"] * 100, color="#c0392b")
    ax[0].set(title="Fraud rate per window (label drift)", xlabel="30-day window", ylabel="% fraud")
    ax[1].bar(eda["window"], eda["n"], color="#2c3e50")
    ax[1].set(title="Transactions per window", xlabel="30-day window", ylabel="count")
    _save(fig, path)


def plot_decay(res, path, metric="pr_auc", title="Static model: performance decay"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model, g in res.groupby("model"):
        g = g.sort_values("window")
        ax.plot(g["window"], g[metric], marker="o", label=model)
    ax.set(title=title, xlabel="Evaluation window (later = further from training)", ylabel=metric)
    ax.legend()
    _save(fig, path)


def plot_policies(res, path, metric="pr_auc"):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, g in res.groupby("policy", sort=False):
        g = g.sort_values("window")
        ax.plot(g["window"], g[metric], marker="o", lw=2 if name == "static" else 1.4, label=name)
    ax.set(title=f"Retraining policies: {metric} per window", xlabel="Evaluation window", ylabel=metric)
    ax.legend(fontsize=8, ncol=2)
    _save(fig, path)


def plot_tradeoff(summary, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(summary["training_rows_used"], summary["mean_pr_auc"], s=60, color="#2980b9")
    for _, r in summary.iterrows():
        ax.annotate(r["policy"], (r["training_rows_used"], r["mean_pr_auc"]), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set(title="Cost vs. benefit of retraining", xlabel="Total training rows used (compute cost proxy)",
           ylabel="Mean PR-AUC over evaluation windows")
    _save(fig, path)


def plot_alert_rate(res, path, target):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    g = res[res["policy"] == "static"].sort_values("window")
    ax.plot(g["window"], g["fixed_alert_rate"] * 100, marker="o", label="static model, frozen threshold")
    ax.axhline(target * 100, color="grey", ls="--", label=f"target ({target*100:.1f}%)")
    ax.set(title="Frozen threshold: share of transactions flagged", xlabel="Evaluation window",
           ylabel="% flagged")
    ax.legend()
    _save(fig, path)


def plot_psi_heatmap(psi_tab, path):
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(psi_tab) + 2))
    im = ax.imshow(psi_tab.values.astype(float), aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.5)
    ax.set_yticks(range(len(psi_tab)), psi_tab.index)
    ax.set_xticks(range(psi_tab.shape[1]), psi_tab.columns)
    ax.set(title="Feature drift (PSI) of top features vs. reference windows", xlabel="Window")
    ax.grid(False)
    fig.colorbar(im, label="PSI")
    _save(fig, path)


def plot_importance(tab, path, top=15):
    t = tab.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(t["feature"], t["importance"], color="#16a085")
    ax.set(title=f"Top {top} features ({t['method'].iloc[0]})")
    _save(fig, path)


def plot_adv_auc(drift_df, path):
    d = drift_df.dropna(subset=["adversarial_auc"])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(d["window"], d["adversarial_auc"], marker="o", color="#8e44ad")
    ax.axhline(0.5, color="grey", ls="--", label="no drift (AUC = 0.5)")
    ax.set(title="Adversarial validation: can we tell new data from old?", xlabel="Window",
           ylabel="AUC", ylim=(0.45, 1.0))
    ax.legend()
    _save(fig, path)
