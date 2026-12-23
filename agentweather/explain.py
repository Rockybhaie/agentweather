"""Model explainability: SHAP (global + per-row) and LIME (local).

* SHAP TreeExplainer on the Random Forest and LinearExplainer on Ridge give
  global importances (mean |SHAP|) for every target; per-row SHAP values of the
  Random Forest feed the dashboard's beeswarm plot.
* LIME explains the Random Forest's forecast for the most recent row, i.e.
  "why is tomorrow's value what it is".
Results are written to the feature store and as PNGs into the model artifact.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .utils import log, naive_utc, utcnow


def shap_tables(model, frame: pd.DataFrame, idx: np.ndarray, train_run_id: str, max_rows: int = 300,
                top_k_samples: int = 10, with_samples: bool = True):
    """-> (importance_df, samples_df) for a fitted Ridge/RF forecaster."""
    import shap

    rng = np.random.default_rng(config.RANDOM_SEED)
    idx = np.asarray(idx)
    if len(idx) > max_rows:
        idx = np.sort(rng.choice(idx, max_rows, replace=False))
    X = frame[model.feature_cols].iloc[idx]
    created = naive_utc(utcnow())
    imp_rows, sample_rows = [], []
    for target, est in model.models.items():
        try:
            if model.model_type == "random_forest":
                explainer = shap.TreeExplainer(est)
                values = explainer.shap_values(X.to_numpy(dtype=float), check_additivity=False)
            else:  # Ridge pipeline: explain the linear model on transformed inputs
                Xt = est[:-1].transform(X.to_numpy(dtype=float))
                explainer = shap.LinearExplainer(est[-1], Xt)
                values = explainer.shap_values(Xt)
        except Exception as exc:
            log.warning("SHAP failed for %s/%s: %s", model.model_type, target, exc)
            continue
        values = np.asarray(values)
        mean_abs = np.abs(values).mean(axis=0)
        order = np.argsort(-mean_abs)
        for rank, j in enumerate(order[:25]):
            imp_rows.append({"train_run_id": train_run_id, "model_type": model.model_type, "target": target,
                             "feature": model.feature_cols[j], "mean_abs_shap": float(mean_abs[j]),
                             "rank": rank + 1, "created_at": created})
        if with_samples:
            for j in order[:top_k_samples]:
                col = X.iloc[:, j].to_numpy(dtype=float)
                lo, hi = np.nanmin(col), np.nanmax(col)
                norm = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col)
                for r in range(len(X)):
                    sample_rows.append({"train_run_id": train_run_id, "target": target, "row_id": int(idx[r]),
                                        "feature": model.feature_cols[j], "shap_value": float(values[r, j]),
                                        "feature_value": float(col[r]), "feature_value_norm": float(norm[r]),
                                        "created_at": created})
    return pd.DataFrame(imp_rows), pd.DataFrame(sample_rows)


def lime_table(model, frame: pd.DataFrame, train_idx: np.ndarray, explain_pos: int, train_run_id: str,
               num_features: int = 10) -> pd.DataFrame:
    from lime.lime_tabular import LimeTabularExplainer

    rng = np.random.default_rng(config.RANDOM_SEED)
    sample = np.sort(rng.choice(np.asarray(train_idx), min(2000, len(train_idx)), replace=False))
    Xtrain = frame[model.feature_cols].iloc[sample].to_numpy(dtype=float)
    Xtrain = np.nan_to_num(Xtrain, nan=np.nanmedian(Xtrain))
    explainer = LimeTabularExplainer(Xtrain, feature_names=model.feature_cols, mode="regression",
                                     discretize_continuous=True, random_state=config.RANDOM_SEED)
    row = np.nan_to_num(frame[model.feature_cols].iloc[explain_pos].to_numpy(dtype=float))
    created = naive_utc(utcnow())
    origin = naive_utc(frame.index[explain_pos])
    rows = []
    for target, est in model.models.items():
        try:
            exp = explainer.explain_instance(row, est.predict, num_features=num_features, num_samples=1500)
        except Exception as exc:
            log.warning("LIME failed for %s: %s", target, exc)
            continue
        pred = float(est.predict(row[None, :])[0])
        icpt = exp.intercept
        icpt = next(iter(icpt.values())) if isinstance(icpt, dict) else np.ravel(icpt)[0]
        for rule, weight in exp.as_list():
            rows.append({"train_run_id": train_run_id, "target": target, "feature_rule": rule,
                         "weight": float(weight), "prediction": pred, "intercept": float(icpt),
                         "origin_time": origin, "created_at": created})
    return pd.DataFrame(rows)


def save_plots(importance: pd.DataFrame, out_dir: Path, model_type: str = "random_forest") -> list[Path]:
    """Static SHAP bar charts per target (stored with the registry model)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    if importance.empty:
        return paths
    sub = importance[importance["model_type"] == model_type]
    for target, g in sub.groupby("target"):
        g = g.sort_values("mean_abs_shap").tail(15)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(g["feature"], g["mean_abs_shap"], color="#2a6f97")
        ax.set_title(f"SHAP importance – {target} ({model_type})")
        ax.set_xlabel("mean |SHAP value|")
        fig.tight_layout()
        p = out_dir / f"shap_{model_type}_{target}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        paths.append(p)
    return paths
