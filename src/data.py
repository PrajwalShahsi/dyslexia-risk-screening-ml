"""Data loading, cleaning, feature engineering, and leakage-free splitting.

Fixes four critical issues present in the original prototype:
1. String labels ("Yes"/"No") previously compared against integer 1 (wiping out all positives).
2. 2,521 locale-corrupted Accuracy/Missrate cells (e.g. 0.375 stored as 375) recomputed from Hits/Clicks.
3. Inconsistent Score columns (Score == Hits on Desktop vs. Score == Clicks on Tablet) dropped.
4. Removed naive concatenation with the unrelated Autism screening CSV and its Class target leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_COLS,
    DESKTOP_CSV,
    NUM_ROUNDS,
    SAMPLE_CSV_PATH,
    SEED,
    TABLET_CSV,
    TARGET_COL,
    TEST_SIZE,
    VAL_SIZE,
)


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    numeric_cols: list[str]
    categorical_cols: list[str]
    cleaning_report: dict


def load_raw_dytective(
    desktop_path: Path = DESKTOP_CSV,
    tablet_path: Path = TABLET_CSV,
) -> Tuple[pd.DataFrame, dict]:
    """Load Dytective Desktop and Tablet CSVs with unified schema."""
    if not desktop_path.exists() or not tablet_path.exists():
        raise FileNotFoundError(
            f"Missing raw CSVs in {desktop_path.parent}. "
            "Run `python scripts/download_data.py` or place Dyt-desktop.csv and Dyt-tablet.csv in data/raw/."
        )

    desktop = pd.read_csv(desktop_path, sep=";", na_values=["NULL", "", "NA"])
    tablet = pd.read_csv(tablet_path, sep=";", na_values=["NULL", "", "NA"])

    desktop = pd.concat(
        [desktop, pd.Series("desktop", index=desktop.index, name="Device")], axis=1
    )
    tablet = pd.concat(
        [tablet, pd.Series("tablet", index=tablet.index, name="Device")], axis=1
    )

    raw = pd.concat([desktop, tablet], ignore_index=True)

    acc_cols = [f"Accuracy{i}" for i in range(1, NUM_ROUNDS + 1)]
    corrupted_acc = int((raw[acc_cols].apply(pd.to_numeric, errors="coerce") > 1.0).sum().sum())

    report = {
        "desktop_rows": int(len(desktop)),
        "tablet_rows": int(len(tablet)),
        "combined_raw_rows": int(len(raw)),
        "corrupted_accuracy_cells_fixed": corrupted_acc,
    }
    return raw, report


def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Dytective game columns and compute row-wise behavioral aggregates.

    Strictly row-wise transformations so this function is 100% safe against
    train/val/test data leakage and can be reused identically at inference time.
    """
    out = df.copy()

    # Standardize categorical text
    for col in CATEGORICAL_COLS:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip().str.lower()

    out["Age"] = pd.to_numeric(out["Age"], errors="coerce")

    clicks_cols: list[str] = []
    hits_cols: list[str] = []
    misses_cols: list[str] = []
    acc_cols: list[str] = []
    missrate_cols: list[str] = []
    score_cols: list[str] = []

    for i in range(1, NUM_ROUNDS + 1):
        c_col = f"Clicks{i}"
        h_col = f"Hits{i}"
        m_col = f"Misses{i}"
        a_col = f"Accuracy{i}"
        mr_col = f"Missrate{i}"
        s_col = f"Score{i}"

        clicks_cols.append(c_col)
        hits_cols.append(h_col)
        misses_cols.append(m_col)
        acc_cols.append(a_col)
        missrate_cols.append(mr_col)
        if s_col in out.columns:
            score_cols.append(s_col)

        c = pd.to_numeric(out[c_col], errors="coerce")
        h = pd.to_numeric(out[h_col], errors="coerce")
        m = pd.to_numeric(out[m_col], errors="coerce")

        out[c_col] = c
        out[h_col] = h
        out[m_col] = m

        # Recompute Accuracy & Missrate cleanly from raw counts to eliminate
        # missing-decimal CSV corruption (e.g., 375 instead of 0.375).
        valid_round = c.notna() & h.notna()
        acc = pd.Series(np.nan, index=out.index, dtype=float)
        pos_clicks = valid_round & (c > 0)
        zero_clicks = valid_round & (c == 0)
        acc.loc[pos_clicks] = np.clip(h.loc[pos_clicks] / c.loc[pos_clicks], 0.0, 1.0)
        acc.loc[zero_clicks] = 0.0
        out[a_col] = acc

        valid_m = c.notna() & m.notna()
        mr = pd.Series(np.nan, index=out.index, dtype=float)
        pos_clicks_m = valid_m & (c > 0)
        zero_clicks_m = valid_m & (c == 0)
        mr.loc[pos_clicks_m] = np.clip(m.loc[pos_clicks_m] / c.loc[pos_clicks_m], 0.0, 1.0)
        mr.loc[zero_clicks_m] = 0.0
        out[mr_col] = mr

    # Drop inconsistent Score columns (Score == Hits on Desktop vs. Clicks on Tablet)
    if score_cols:
        out = out.drop(columns=score_cols)

    # Row-wise behavioral aggregate features across all 32 game rounds
    clicks_mat = out[clicks_cols]
    hits_mat = out[hits_cols]
    misses_mat = out[misses_cols]
    acc_mat = out[acc_cols]
    mr_mat = out[missrate_cols]

    agg = pd.DataFrame(index=out.index)
    agg["rounds_observed"] = clicks_mat.notna().sum(axis=1).astype(float)
    agg["rounds_attempted"] = (clicks_mat.fillna(0) > 0).sum(axis=1).astype(float)
    agg["total_clicks"] = clicks_mat.sum(axis=1, min_count=1)
    agg["total_hits"] = hits_mat.sum(axis=1, min_count=1)
    agg["total_misses"] = misses_mat.sum(axis=1, min_count=1)

    denom = agg["total_clicks"].replace(0, np.nan)
    agg["overall_hit_rate"] = (agg["total_hits"] / denom).clip(0.0, 1.0).fillna(0.0)
    agg["overall_miss_rate"] = (agg["total_misses"] / denom).clip(0.0, 1.0).fillna(0.0)
    agg["hits_per_attempted_round"] = (
        agg["total_hits"] / agg["rounds_attempted"].replace(0, np.nan)
    ).fillna(0.0)
    agg["clicks_per_attempted_round"] = (
        agg["total_clicks"] / agg["rounds_attempted"].replace(0, np.nan)
    ).fillna(0.0)

    agg["mean_accuracy"] = acc_mat.mean(axis=1)
    agg["std_accuracy"] = acc_mat.std(axis=1)
    agg["median_accuracy"] = acc_mat.median(axis=1)
    agg["min_accuracy"] = acc_mat.min(axis=1)
    agg["mean_missrate"] = mr_mat.mean(axis=1)
    agg["max_missrate"] = mr_mat.max(axis=1)

    early_acc = out[[f"Accuracy{i}" for i in range(1, 11)]].mean(axis=1)
    mid_acc = out[[f"Accuracy{i}" for i in range(11, 22)]].mean(axis=1)
    late_acc = out[[f"Accuracy{i}" for i in range(22, 33)]].mean(axis=1)

    agg["early_mean_accuracy"] = early_acc
    agg["mid_mean_accuracy"] = mid_acc
    agg["late_mean_accuracy"] = late_acc
    agg["accuracy_drop_early_to_late"] = early_acc - late_acc
    agg["zero_hit_rounds"] = ((clicks_mat > 0) & (hits_mat == 0)).sum(axis=1).astype(float)
    agg["perfect_rounds"] = ((clicks_mat > 0) & (acc_mat >= 0.999)).sum(axis=1).astype(float)

    out = pd.concat([out, agg], axis=1)
    return out


def prepare_splits(
    desktop_path: Path = DESKTOP_CSV,
    tablet_path: Path = TABLET_CSV,
    save_sample: bool = True,
) -> DatasetSplit:
    """Load, clean, deduplicate, and create stratified 70/15/15 train/val/test splits."""
    raw, report = load_raw_dytective(desktop_path, tablet_path)

    # Encode target cleanly ("Yes" -> 1, "No" -> 0)
    target_raw = raw[TARGET_COL].astype(str).str.strip().str.lower()
    valid_targets = {"yes": 1, "no": 0}
    unknown = set(target_raw.unique()) - set(valid_targets.keys())
    if unknown:
        raise ValueError(f"Unexpected Dyslexia target values: {unknown}")
    y_all = target_raw.map(valid_targets).astype(int)

    X_raw = raw.drop(columns=[TARGET_COL])
    X_clean = clean_and_engineer_features(X_raw)

    # Deduplicate exact feature+label records to avoid train/test leakage
    combined = X_clean.copy()
    combined[TARGET_COL] = y_all
    before_dedup = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(combined)

    y = combined[TARGET_COL].astype(int)
    X = combined.drop(columns=[TARGET_COL])

    # Stratified train / (val + test), then val / test
    holdout_ratio = VAL_SIZE + TEST_SIZE
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=holdout_ratio, stratify=y, random_state=SEED
    )
    rel_test = TEST_SIZE / holdout_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test, stratify=y_temp, random_state=SEED
    )

    categorical_cols = [c for c in CATEGORICAL_COLS if c in X.columns]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    report.update(
        {
            "duplicates_removed": int(duplicates_removed),
            "final_rows": int(len(X)),
            "num_features": int(X.shape[1]),
            "positive_count": int(y.sum()),
            "negative_count": int((y == 0).sum()),
            "positive_rate": round(float(y.mean()), 4),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
        }
    )

    if save_sample:
        export_sample_inputs(raw, y_test.index, X_test, y_test)

    return DatasetSplit(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        cleaning_report=report,
    )


def export_sample_inputs(
    raw_df: pd.DataFrame,
    test_indices: pd.Index,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_pos: int = 3,
    n_neg: int = 2,
) -> Path:
    """Save 5 real holdout test examples (3 positive, 2 negative) to data/sample/."""
    SAMPLE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    pos_idx = y_test[y_test == 1].index[:n_pos].tolist()
    neg_idx = y_test[y_test == 0].index[:n_neg].tolist()
    chosen = pos_idx + neg_idx

    # Save cleaned feature rows + ground-truth label for immediate smoke testing & app demo
    sample_df = X_test.loc[chosen].copy()
    sample_df["GroundTruth_Dyslexia"] = y_test.loc[chosen].values
    sample_df.to_csv(SAMPLE_CSV_PATH, index=False)
    return SAMPLE_CSV_PATH


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer fit strictly on training folds."""
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
