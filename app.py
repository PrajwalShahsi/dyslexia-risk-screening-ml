"""Streamlit demo app for Dyslexia Risk Screening with live SHAP explanations."""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    EXPLAIN_DIR,
    METADATA_PATH,
    METRICS_DIR,
    METRICS_JSON_PATH,
    MODEL_PATH,
    NUM_ROUNDS,
    SAMPLE_CSV_PATH,
)
from src.data import clean_and_engineer_features
from src.explain import explain_single_row

st.set_page_config(
    page_title="Dyslexia Risk Screening — ML + SHAP",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error("Trained model not found. Run `python -m src.train` first.")
        st.stop()
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8")) if METRICS_JSON_PATH.exists() else {}
    return pipeline, metadata, metrics


def render_shap_bar(shap_df: pd.DataFrame) -> None:
    df = shap_df.iloc[::-1]
    colors = ["#ef4444" if v > 0 else "#3b82f6" for v in df["shap_value"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
    ax.barh(df["feature"], df["shap_value"], color=colors)
    ax.axvline(0.0, color="#111827", linewidth=1)
    ax.set_xlabel("SHAP Contribution to Dyslexia Log-Odds (+ increases risk, - lowers risk)")
    ax.set_title("Top Local Feature Drivers for This Prediction")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def build_simulated_row(
    age: int,
    gender: str,
    native_lang: str,
    other_lang: str,
    device: str,
    early_clicks: int,
    early_acc: float,
    mid_clicks: int,
    mid_acc: float,
    late_clicks: int,
    late_acc: float,
) -> pd.DataFrame:
    row: dict[str, object] = {
        "Gender": gender,
        "Nativelang": native_lang,
        "Otherlang": other_lang,
        "Age": age,
        "Device": device,
    }
    for i in range(1, NUM_ROUNDS + 1):
        if i <= 10:
            c, acc = early_clicks, early_acc
        elif i <= 21:
            c, acc = mid_clicks, mid_acc
        else:
            c, acc = late_clicks, late_acc
        h = int(round(c * acc))
        m = max(c - h, 0)
        row[f"Clicks{i}"] = float(c)
        row[f"Hits{i}"] = float(h)
        row[f"Misses{i}"] = float(m)
        row[f"Accuracy{i}"] = float(acc)
        row[f"Missrate{i}"] = float(1.0 - acc)
    return clean_and_engineer_features(pd.DataFrame([row]))


def main() -> None:
    pipeline, metadata, metrics = load_artifacts()
    default_thr = float(metadata.get("best_threshold", 0.5))
    feature_cols = metadata["feature_columns"]

    st.title("Dyslexia Risk Screening — Explainable Tabular ML")
    st.caption(
        "Trained on the Dytective behavioral screening dataset (5,039 participants, 32 gamified reading rounds). "
        "Screening aid only — not a medical diagnosis."
    )

    with st.sidebar:
        st.header("Inference Controls")
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=default_thr,
            step=0.01,
            help="Default is calibrated on the validation set to maximize Macro F1. Lowering increases screening recall.",
        )
        st.info(
            f"**Selected Model:** `{metadata['best_model']}`\n\n"
            f"**Val-Calibrated Threshold:** `{default_thr:.3f}`\n\n"
            f"**Features:** `{len(feature_cols)}`"
        )

    tab_sample, tab_sim, tab_eval = st.tabs(
        ["Sample / CSV Screening", "Interactive Simulator", "Evaluation & Global SHAP"]
    )

    with tab_sample:
        st.subheader("Run Live Screening on Holdout Sample Profiles or Uploaded CSV")
        uploaded = st.file_uploader("Upload CSV (optional; defaults to bundled data/sample/sample_inputs.csv)", type=["csv"])

        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            if "mean_accuracy" not in df_in.columns and "Clicks1" in df_in.columns:
                if "Device" not in df_in.columns:
                    df_in["Device"] = "desktop"
                df_in = clean_and_engineer_features(df_in)
        else:
            df_in = pd.read_csv(SAMPLE_CSV_PATH)

        ground_truth = df_in["GroundTruth_Dyslexia"] if "GroundTruth_Dyslexia" in df_in.columns else None
        X_in = df_in[feature_cols]

        idx = st.selectbox(
            "Choose a participant row to inspect:",
            options=list(range(len(X_in))),
            format_func=lambda i: (
                f"Sample #{i + 1} — Age {int(X_in.iloc[i]['Age'])}, "
                f"{str(X_in.iloc[i]['Device']).title()}, "
                f"Mean Acc {X_in.iloc[i]['mean_accuracy']:.2f}"
                + (f" (True: {'Dyslexia' if int(ground_truth.iloc[i]) == 1 else 'No Dyslexia'})" if ground_truth is not None else "")
            ),
        )

        row_df = X_in.iloc[[idx]]
        prob = float(pipeline.predict_proba(row_df)[0, 1])
        pred = int(prob >= threshold)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted Risk", "Elevated (Dyslexia)" if pred == 1 else "Low Risk (No Dyslexia)")
        c2.metric("Dyslexia Probability", f"{prob * 100:.1f}%")
        c3.metric("Mean Round Accuracy", f"{float(row_df['mean_accuracy'].iloc[0]) * 100:.1f}%")
        c4.metric("Total Hits / Clicks", f"{int(row_df['total_hits'].iloc[0])} / {int(row_df['total_clicks'].iloc[0])}")

        shap_df = explain_single_row(pipeline, row_df, top_k=12)
        col_plot, col_tbl = st.columns([3, 2])
        with col_plot:
            render_shap_bar(shap_df)
        with col_tbl:
            st.markdown("**Top Local SHAP Drivers**")
            st.dataframe(shap_df[["feature", "value", "shap_value"]].round(4), use_container_width=True, hide_index=True)

    with tab_sim:
        st.subheader("Simulate a Participant Profile")
        s1, s2, s3 = st.columns(3)
        with s1:
            age = st.slider("Age (years)", 7, 17, 10)
            gender = st.selectbox("Gender", ["male", "female"])
            device = st.selectbox("Device", ["desktop", "tablet"])
            native_lang = st.selectbox("Native Language Matches Test?", ["yes", "no"])
            other_lang = st.selectbox("Speaks Other Language?", ["yes", "no"])
        with s2:
            early_clicks = st.slider("Early Rounds (1–10) Avg Clicks", 1, 20, 6)
            early_acc = st.slider("Early Rounds Avg Accuracy", 0.0, 1.0, 0.75, 0.05)
            mid_clicks = st.slider("Mid Rounds (11–21) Avg Clicks", 1, 20, 5)
            mid_acc = st.slider("Mid Rounds Avg Accuracy", 0.0, 1.0, 0.65, 0.05)
        with s3:
            late_clicks = st.slider("Late Rounds (22–32) Avg Clicks", 0, 30, 8)
            late_acc = st.slider("Late Rounds Avg Accuracy", 0.0, 1.0, 0.25, 0.05)

        sim_df = build_simulated_row(
            age, gender, native_lang, other_lang, device,
            early_clicks, early_acc, mid_clicks, mid_acc, late_clicks, late_acc,
        )[feature_cols]
        sim_prob = float(pipeline.predict_proba(sim_df)[0, 1])
        sim_pred = int(sim_prob >= threshold)

        m1, m2 = st.columns(2)
        m1.metric("Simulated Prediction", "Elevated (Dyslexia)" if sim_pred == 1 else "Low Risk (No Dyslexia)")
        m2.metric("Dyslexia Probability", f"{sim_prob * 100:.1f}%")

        sim_shap = explain_single_row(pipeline, sim_df, top_k=10)
        render_shap_bar(sim_shap)

    with tab_eval:
        st.subheader("Holdout Test Set Performance & Global Explainability")
        if metrics:
            tm = metrics["test_metrics"]
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("ROC-AUC", f"{tm['roc_auc']:.4f}")
            k2.metric("PR-AUC", f"{tm['pr_auc']:.4f}")
            k3.metric("Macro F1", f"{tm['macro_f1']:.4f}")
            k4.metric("Accuracy", f"{tm['accuracy']:.4f}")
            k5.metric("Balanced Acc", f"{tm['balanced_accuracy']:.4f}")

        img_cols = st.columns(2)
        cm_img = METRICS_DIR / "confusion_matrix.png"
        roc_img = METRICS_DIR / "roc_pr_curves.png"
        if cm_img.exists():
            img_cols[0].image(str(cm_img), caption="Holdout Test Confusion Matrix", use_container_width=True)
        if roc_img.exists():
            img_cols[1].image(str(roc_img), caption="ROC & Precision-Recall Curves", use_container_width=True)

        exp_cols = st.columns(2)
        shap_sum = EXPLAIN_DIR / "shap_summary.png"
        shap_loc = EXPLAIN_DIR / "shap_local_positive.png"
        if shap_sum.exists():
            exp_cols[0].image(str(shap_sum), caption="Global SHAP Summary (Beeswarm)", use_container_width=True)
        if shap_loc.exists():
            exp_cols[1].image(str(shap_loc), caption="Local SHAP Waterfall (True Positive Case)", use_container_width=True)


if __name__ == "__main__":
    main()
