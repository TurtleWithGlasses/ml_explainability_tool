import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import shap


def render_global_view(shap_values, df: pd.DataFrame, feature_names: list):
    st.subheader("🌐 Global View — What Matters Most Overall?")
    st.caption(
        "Global explanations show which features have the biggest influence "
        "on the model's predictions **across the entire dataset**."
    )

    mean_shap = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": mean_shap})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    top_feature = importance_df.iloc[0]["feature"]
    top_score   = importance_df.iloc[0]["importance"]
    n_features  = len(feature_names)
    cumsum = importance_df["importance"].cumsum() / importance_df["importance"].sum()
    n_80pct = int((cumsum <= 0.80).sum()) + 1

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Features", n_features)
    col2.metric("Most Important Feature", top_feature)
    col3.metric("Top Feature SHAP Score", f"{top_score:.4f}")
    col4.metric("Features Driving 80% of Impact", n_80pct)

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Feature Importance (Mean |SHAP|)**")
        st.caption("Higher = more influence on predictions on average.")
        _render_importance_bar(importance_df)

    with col_right:
        st.markdown("**SHAP Beeswarm Plot**")
        st.caption(
            "Each dot is one data row. "
            "Red = high feature value, Blue = low. "
            "Position = impact on prediction."
        )
        _render_beeswarm(shap_values, df, feature_names)

    st.divider()

    st.markdown("**Feature Importance Table**")
    importance_df["rank"] = range(1, len(importance_df) + 1)
    importance_df["importance"] = importance_df["importance"].round(5)
    importance_df["% of total"] = (
        importance_df["importance"] / importance_df["importance"].sum() * 100
    ).round(2)

    st.dataframe(
        importance_df[["rank", "feature", "importance", "% of total"]],
        hide_index=True,
        use_container_width=True,
    )


def _render_importance_bar(importance_df: pd.DataFrame):
    top_n = importance_df.head(15)
    fig = px.bar(
        top_n[::-1],
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale=["#1a1a2e", "#F5A623"],
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Mean |SHAP value|",
        yaxis_title="",
        coloraxis_showscale=False,
        plot_bgcolor="#111",
        paper_bgcolor="#111",
        font=dict(color="#EEE"),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_beeswarm(shap_values, df, feature_names):
    """SHAP beeswarm via matplotlib. summary_plot manages its own figure."""
    shap.summary_plot(
        shap_values,
        df,
        feature_names=feature_names,
        show=False,
        plot_size=None,
        max_display=12,
    )
    fig = plt.gcf()
    fig.set_facecolor("#111111")
    ax = plt.gca()
    ax.set_facecolor("#111111")
    ax.tick_params(colors="#EEE")
    ax.xaxis.label.set_color("#EEE")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()
