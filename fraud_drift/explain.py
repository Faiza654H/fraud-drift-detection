"""Which features drive the model? (built-in importance, permutation importance, optional SHAP)"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .models import TrainedModel


def importance_table(tm: TrainedModel, X, y, idx, seed=0, max_n=5000) -> pd.DataFrame:
    model = tm.model
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
        method = "model_builtin"
    else:  # e.g. scikit-learn HistGradientBoosting: use permutation importance on a sample
        rng = np.random.default_rng(seed)
        sub = rng.choice(idx, min(max_n, len(idx)), replace=False)
        r = permutation_importance(model, X.iloc[sub][tm.features], y[sub],
                                   scoring="average_precision", n_repeats=3, random_state=seed)
        imp, method = r.importances_mean, "permutation_ap"
    tab = pd.DataFrame({"feature": tm.features, "importance": imp, "method": method})
    return tab.sort_values("importance", ascending=False).reset_index(drop=True)


def shap_summary(tm: TrainedModel, X, idx, out_path, max_n=3000, seed=0) -> bool:
    """Save a SHAP beeswarm plot. Returns False if SHAP is not installed."""
    try:
        import matplotlib.pyplot as plt
        import shap
    except ImportError:
        print("[info] shap not installed - skipping SHAP plot (pip install shap to enable).")
        return False
    rng = np.random.default_rng(seed)
    sub = rng.choice(idx, min(max_n, len(idx)), replace=False)
    Xs = X.iloc[sub][tm.features]
    sv = shap.TreeExplainer(tm.model).shap_values(Xs)
    if isinstance(sv, list):
        sv = sv[1]
    shap.summary_plot(sv, Xs, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return True
