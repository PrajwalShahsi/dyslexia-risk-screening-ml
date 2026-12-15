"""SHAP explainability for the trained Dyslexia screening pipeline.

Generates:
  - assets/explainability/shap_summary.png (global beeswarm plot)
  - assets/explainability/shap_bar.png (global mean |SHAP| feature importance)
  - assets/explainability/shap_local_positive.png (local waterfall for a positive holdout case)

Also exposes `explain_single_row()` for live explanations inside Streamlit (`app.py`).
"""

from __future__ import annotations

import json
from typing import Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import EXPLAIN_DIR, METADATA_PATH, MODEL_PATH
from src.data import prepare_splits


def _extract_positive_shap(raw_values: np.ndarray | list, expected_value) -> Tuple[np.ndarray, float]:
    """Normalize SHAP outputs across LightGBM / RandomForest / SHAP versions to positive-class 2D array."""
    if isinstance(raw_values, list):
        vals = np.asarray(raw_values[1])
        base = float(expected_value[1]) if np.ndim(expected_value) > 0 else float(expected_value)
    else:
        arr = np.asarray(raw_values)
        if arr.ndim == 3:
            vals = arr[:, :, 1]
            base = float(expected_value[1]) if np.ndim(expected_value) > 0 else float(expected_value)
        else:
            vals = arr
            base = float(expected_value[1]) if (np.ndim(expected_value) > 0 and len(expected_value) > 1) else float(np.ravel(expected_value)[0])
    return vals, base


def _transform_with_names(pipeline, X: pd.DataFrame) -> Tuple[np.ndarray, list[str]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    X_trans = preprocessor.transform(X)
    feature_names = list(preprocessor.get_feature_names_out())
    return np.asarray(X_trans, dtype=float), feature_names


def explain_single_row(pipeline, X_row: pd.DataFrame, top_k: int = 12) -> pd.DataFrame:
    """Compute top-k SHAP feature contributions for a single participant row."""
    classifier = pipeline.named_steps["classifier"]
    X_trans, feature_names = _transform_with_names(pipeline, X_row)

    explainer = shap.TreeExplainer(classifier)
    raw_shap = explainer.shap_values(X_trans)
    shap_vals, _ = _extract_positive_shap(raw_shap, explainer.expected_value)
    row_shap = shap_vals[0]

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "value": X_trans[0],
            "shap_value": row_shap,
            "abs_shap": np.abs(row_shap),
        }
    )
    return df.sort_values("abs_shap", ascending=False).head(top_k).reset_index(drop=True)


def generate_explainability_artifacts() -> None:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run `python -m src.train` first.")

    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    split = prepare_splits(save_sample=False)

    classifier = pipeline.named_steps["classifier"]
    X_test_trans, feature_names = _transform_with_names(pipeline, split.X_test)
    X_test_df = pd.DataFrame(X_test_trans, columns=feature_names)

    explainer = shap.TreeExplainer(classifier)
    raw_shap = explainer.shap_values(X_test_trans)
    shap_vals, base_value = _extract_positive_shap(raw_shap, explainer.expected_value)

    # 1. Global SHAP Beeswarm Summary
    plt.figure(figsize=(10.0, 6.2), dpi=200)
    shap.summary_plot(shap_vals, X_test_df, max_display=15, show=False)
    plt.title(f"SHAP Global Feature Impact ({metadata['best_model']})", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(EXPLAIN_DIR / "shap_summary.png", bbox_inches="tight")
    plt.close()

    # 2. Global Mean |SHAP| Bar Chart
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs)[-15:]
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=200)
    ax.barh([feature_names[i] for i in top_idx], mean_abs[top_idx], color="#2563eb")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Dyslexia Log-Odds)")
    ax.set_title("Top 15 Most Influential Behavioral Features (Holdout Test Set)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(EXPLAIN_DIR / "shap_bar.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Local Waterfall Explanation for Highest-Confidence True Positive
    probs = pipeline.predict_proba(split.X_test)[:, 1]
    y_test = split.y_test.to_numpy()
    pos_indices = np.where(y_test == 1)[0]
    best_pos_i = int(pos_indices[np.argmax(probs[pos_indices])])

    exp = shap.Explanation(
        values=shap_vals[best_pos_i],
        base_values=base_value,
        data=X_test_trans[best_pos_i],
        feature_names=feature_names,
    )
    plt.figure(figsize=(10.0, 6.2), dpi=200)
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title(
        f"Local SHAP Explanation — True Positive Test Case (P={probs[best_pos_i]:.3f})",
        fontsize=11,
        pad=12,
    )
    plt.tight_layout()
    plt.savefig(EXPLAIN_DIR / "shap_local_positive.png", bbox_inches="tight")
    plt.close()

    # Print top 10 features for transparency
    top10 = [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)}
        for i in np.argsort(mean_abs)[::-1][:10]
    ]
    print("Top 10 global SHAP features:")
    print(json.dumps(top10, indent=2))
    print(f"Saved SHAP plots to {EXPLAIN_DIR}")


if __name__ == "__main__":
    generate_explainability_artifacts()
