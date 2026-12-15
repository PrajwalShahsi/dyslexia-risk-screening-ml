"""Evaluation script: generates genuine test metrics and publication plots."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

from src.config import (
    CLASS_NAMES,
    METADATA_PATH,
    METRICS_DIR,
    METRICS_JSON_PATH,
    MODEL_PATH,
    MODELS_DIR,
)
from src.data import prepare_splits
from src.train import compute_metrics


MODEL_LABELS = {
    "logistic_regression_baseline": "Logistic Regression (Baseline)",
    "random_forest": "Random Forest",
    "lightgbm_tuned": "LightGBM (Tuned)",
}


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_label: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=200)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=f"Holdout Test Confusion Matrix — {model_label}",
    )

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > 0.5 else "#111827"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(y_true: np.ndarray, probs_by_model: dict[str, np.ndarray], out_path: Path) -> None:
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200)

    for name, probs in probs_by_model.items():
        label = MODEL_LABELS.get(name, name)
        RocCurveDisplay.from_predictions(y_true, probs, name=label, ax=ax_roc)
        PrecisionRecallDisplay.from_predictions(y_true, probs, name=label, ax=ax_pr)

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random Chance")
    ax_roc.set_title("Holdout Test ROC Curves")
    ax_roc.grid(alpha=0.25)
    ax_roc.legend(loc="lower right", fontsize=9)

    baseline_rate = float(np.mean(y_true))
    ax_pr.axhline(baseline_rate, linestyle="--", color="gray", linewidth=1, label=f"Prevalence ({baseline_rate:.3f})")
    ax_pr.set_title("Holdout Test Precision-Recall Curves")
    ax_pr.grid(alpha=0.25)
    ax_pr.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(comparison: dict, out_path: Path) -> None:
    metric_keys = ["roc_auc", "pr_auc", "macro_f1", "balanced_accuracy", "accuracy"]
    metric_labels = ["ROC-AUC", "PR-AUC", "Macro F1", "Balanced Acc", "Accuracy"]

    model_names = list(comparison.keys())
    x = np.arange(len(metric_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=200)
    colors = ["#64748b", "#0ea5e9", "#10b981"]

    for idx, name in enumerate(model_names):
        vals = [comparison[name]["test"][k] for k in metric_keys]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=MODEL_LABELS.get(name, name), color=colors[idx % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylabel("Score")
    ax.set_title("Holdout Test Set Performance — Baseline vs. Tuned Models")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def evaluate() -> dict:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run `python -m src.train` first.")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    split = prepare_splits(save_sample=False)
    y_test = split.y_test.to_numpy()

    best_name = metadata["best_model"]
    best_thr = float(metadata["best_threshold"])
    best_pipeline = joblib.load(MODEL_PATH)

    probs_by_model: dict[str, np.ndarray] = {}
    for name in metadata["model_comparison"].keys():
        mpath = MODELS_DIR / f"{name}.joblib"
        if mpath.exists():
            pipe = joblib.load(mpath)
            probs_by_model[name] = pipe.predict_proba(split.X_test)[:, 1]

    best_prob = best_pipeline.predict_proba(split.X_test)[:, 1]
    best_pred = (best_prob >= best_thr).astype(int)
    best_metrics = compute_metrics(y_test, best_prob, threshold=best_thr)
    tn, fp, fn, tp = confusion_matrix(y_test, best_pred).ravel()

    report = {
        "best_model": best_name,
        "best_model_label": MODEL_LABELS.get(best_name, best_name),
        "test_metrics": best_metrics,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "model_comparison": metadata["model_comparison"],
        "cleaning_report": metadata["cleaning_report"],
    }
    METRICS_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    plot_confusion_matrix(
        y_test,
        best_pred,
        MODEL_LABELS.get(best_name, best_name),
        METRICS_DIR / "confusion_matrix.png",
    )
    plot_roc_pr_curves(y_test, probs_by_model, METRICS_DIR / "roc_pr_curves.png")
    plot_model_comparison(metadata["model_comparison"], METRICS_DIR / "model_comparison.png")

    print("\n=== Holdout Test Evaluation Summary ===")
    print(json.dumps(report["test_metrics"], indent=2))
    print("Confusion Matrix:", report["confusion_matrix"])
    print(f"Saved evaluation plots and JSON to {METRICS_DIR}")
    return report


if __name__ == "__main__":
    evaluate()
