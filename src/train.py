"""Reproducible training pipeline: baseline vs. tuned models with imbalance handling.

Compares three leakage-free sklearn Pipelines on the exact same stratified split:
  1. Baseline: LogisticRegression (balanced class weights + StandardScaler)
  2. Tree Baseline: RandomForestClassifier (balanced_subsample)
  3. Tuned GBDT: LightGBM (hyperparameter selection + threshold tuning strictly on val set)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.config import METADATA_PATH, MODEL_PATH, MODELS_DIR, SEED
from src.data import build_preprocessor, prepare_splits


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "dyslexia_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "dyslexia_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "dyslexia_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def tune_threshold_on_val(y_val: np.ndarray, val_prob: np.ndarray) -> float:
    """Select probability threshold on validation set to maximize Macro F1."""
    best_thr = 0.5
    best_score = -1.0
    for thr in np.linspace(0.15, 0.85, 141):
        score = f1_score(y_val, (val_prob >= thr).astype(int), average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return round(best_thr, 4)


def train_and_select() -> dict[str, Any]:
    set_global_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    split = prepare_splits(save_sample=True)
    y_train = split.y_train.to_numpy()
    y_val = split.y_val.to_numpy()
    y_test = split.y_test.to_numpy()

    print("Dataset cleaning report:", json.dumps(split.cleaning_report, indent=2))

    candidates: dict[str, Pipeline] = {}

    # 1. Baseline Linear Model
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(split.numeric_cols, split.categorical_cols, scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    C=0.25,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=SEED,
                ),
            ),
        ]
    )
    print("\n[1/3] Training Baseline LogisticRegression...")
    lr_pipe.fit(split.X_train, y_train)
    candidates["logistic_regression_baseline"] = lr_pipe

    # 2. Random Forest Baseline
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(split.numeric_cols, split.categorical_cols, scale_numeric=False)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=14,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    print("[2/3] Training RandomForestClassifier...")
    rf_pipe.fit(split.X_train, y_train)
    candidates["random_forest"] = rf_pipe

    # 3. Tuned LightGBM (selected strictly on Validation ROC-AUC)
    print("[3/3] Tuning LightGBM on validation set...")
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    lgbm_grid = [
        {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 0.5, "reg_lambda": 2.0},
        {"n_estimators": 450, "learning_rate": 0.025, "num_leaves": 31, "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"n_estimators": 600, "learning_rate": 0.02, "num_leaves": 23, "min_child_samples": 35, "subsample": 0.85, "colsample_bytree": 0.6, "reg_alpha": 1.5, "reg_lambda": 5.0},
        {"n_estimators": 350, "learning_rate": 0.04, "num_leaves": 15, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 10.0},
    ]

    best_lgbm_pipe = None
    best_lgbm_params = None
    best_lgbm_val_auc = -1.0

    for idx, params in enumerate(lgbm_grid, start=1):
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(split.numeric_cols, split.categorical_cols, scale_numeric=False)),
                (
                    "classifier",
                    LGBMClassifier(
                        objective="binary",
                        scale_pos_weight=pos_weight,
                        subsample_freq=1,
                        random_state=SEED,
                        n_jobs=-1,
                        verbose=-1,
                        **params,
                    ),
                ),
            ]
        )
        pipe.fit(split.X_train, y_train)
        val_prob = pipe.predict_proba(split.X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_prob)
        print(f"  LGBM config {idx}/{len(lgbm_grid)} -> val ROC-AUC: {val_auc:.4f}")
        if val_auc > best_lgbm_val_auc:
            best_lgbm_val_auc = val_auc
            best_lgbm_pipe = pipe
            best_lgbm_params = params

    assert best_lgbm_pipe is not None
    candidates["lightgbm_tuned"] = best_lgbm_pipe

    # Evaluate all models on Val (for model & threshold selection) and Test (final unbiased report)
    comparison: dict[str, Any] = {}
    best_name = ""
    best_val_roc_auc = -1.0

    for name, pipe in candidates.items():
        val_prob = pipe.predict_proba(split.X_val)[:, 1]
        test_prob = pipe.predict_proba(split.X_test)[:, 1]
        opt_thr = tune_threshold_on_val(y_val, val_prob)

        val_metrics = compute_metrics(y_val, val_prob, threshold=opt_thr)
        test_metrics = compute_metrics(y_test, test_prob, threshold=opt_thr)
        comparison[name] = {
            "val_threshold": opt_thr,
            "val": val_metrics,
            "test": test_metrics,
        }
        print(
            f"Model={name:30s} | Val ROC-AUC={val_metrics['roc_auc']:.4f} | "
            f"Test ROC-AUC={test_metrics['roc_auc']:.4f} | Test Macro-F1={test_metrics['macro_f1']:.4f} "
            f"(thr={opt_thr:.3f})"
        )

        if val_metrics["roc_auc"] > best_val_roc_auc:
            best_val_roc_auc = val_metrics["roc_auc"]
            best_name = name

    best_pipeline = candidates[best_name]
    best_threshold = comparison[best_name]["val_threshold"]

    # Save best model + all comparison models needed for ROC/PR overlay in evaluate.py
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)
    for name, pipe in candidates.items():
        joblib.dump(pipe, MODELS_DIR / f"{name}.joblib", compress=3)

    metadata = {
        "seed": SEED,
        "best_model": best_name,
        "best_threshold": best_threshold,
        "best_lgbm_params": best_lgbm_params,
        "scale_pos_weight": round(pos_weight, 4),
        "feature_columns": list(split.X_train.columns),
        "numeric_columns": split.numeric_cols,
        "categorical_columns": split.categorical_cols,
        "cleaning_report": split.cleaning_report,
        "model_comparison": comparison,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved best model ({best_name}) -> {MODEL_PATH}")
    print(f"Saved metadata -> {METADATA_PATH}")
    return metadata


if __name__ == "__main__":
    train_and_select()
