import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core.explainer import get_expected_value


def render_predictor(model, df: pd.DataFrame, feature_names: list, explainer):
    st.subheader("🎯 Custom Prediction — Try Your Own Values")
    st.caption(
        "Enter your own feature values below. The model will predict a result "
        "and explain exactly why — using SHAP."
    )
    st.divider()

    stats = df.describe()

    st.markdown("**Enter Feature Values**")
    st.caption("Defaults are set to the dataset median. You can enter any value, including out-of-range.")

    input_values = {}
    cols_per_row = 3

    for chunk in [feature_names[i:i + cols_per_row] for i in range(0, len(feature_names), cols_per_row)]:
        cols = st.columns(cols_per_row)
        for i, feat in enumerate(chunk):
            col_stats = stats[feat] if feat in stats.columns else None
            default   = float(col_stats["50%"]) if col_stats is not None else 0.0
            col_min   = float(col_stats["min"])  if col_stats is not None else 0.0
            col_max   = float(col_stats["max"])  if col_stats is not None else 1.0

            input_values[feat] = cols[i].number_input(
                feat,
                value=default,
                format="%.4f",
                help=f"Training range: [{col_min:.3g}, {col_max:.3g}]",
                key=f"pred_input_{feat}",
            )

    st.divider()

    if st.button("⚡ Predict & Explain", use_container_width=False):
        _run_prediction(model, explainer, input_values, feature_names)


def _run_prediction(model, explainer, input_values, feature_names):
    input_df = pd.DataFrame([input_values], columns=feature_names)

    try:
        prediction = model.predict(input_df)[0]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df)[0]
            show_proba = True
        else:
            proba = None
            show_proba = False
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return

    try:
        row_shap = explainer.shap_values(input_df)
        if isinstance(row_shap, list):
            row_shap = row_shap[1]
        row_shap   = np.array(row_shap).flatten()
        base_value = get_expected_value(explainer)
    except Exception as e:
        st.error(f"SHAP explanation failed: {e}")
        return

    st.markdown("### Prediction Result")

    c1, c2, c3 = st.columns(3)
    c1.metric("Model Output",        f"{prediction:.4f}")
    c2.metric("Baseline (avg)",      f"{base_value:.4f}")
    c3.metric("SHAP Δ from baseline", f"{row_shap.sum():+.4f}")

    if show_proba and proba is not None:
        st.markdown(
            "**Class probabilities:** "
            + " | ".join([f"Class {i}: `{p:.2%}`" for i, p in enumerate(proba)])
        )

    st.divider()

    st.markdown("**Why this prediction? — SHAP Breakdown**")
    st.caption("Green = pushes prediction above baseline. Red = pushes it below.")

    indices = np.argsort(np.abs(row_shap))[::-1][:15]
    labels  = [f"{feature_names[i]} = {input_values[feature_names[i]]:.3g}" for i in indices]
    values  = [row_shap[i] for i in indices]
    colors  = ["#2ECC71" if v >= 0 else "#E74C3C" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:.5f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dot", line_color="gray", line_width=1)
    fig.update_layout(
        xaxis_title="SHAP contribution",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="#111",
        paper_bgcolor="#111",
        font=dict(color="#EEE"),
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)
