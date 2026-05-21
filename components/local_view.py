import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core.explainer import get_expected_value


def render_local_view(shap_values, df: pd.DataFrame, feature_names: list, explainer):
    st.subheader("🔬 Local View — Why This Prediction?")
    st.caption(
        "Local explanations show **why the model predicted a specific value "
        "for one individual row** — which features pushed the prediction up or down."
    )

    n_rows = len(df)
    col1, col2 = st.columns([1, 3])

    with col1:
        row_index = st.number_input(
            "Select row index",
            min_value=0,
            max_value=n_rows - 1,
            value=0,
            step=1,
            help=f"Dataset has {n_rows:,} rows (0 to {n_rows - 1})",
        )

    row_shap   = shap_values[row_index]
    row_data   = df.iloc[row_index]
    base_value = get_expected_value(explainer)
    prediction = base_value + row_shap.sum()

    with col2:
        c1, c2, c3 = st.columns(3)
        c1.metric("Row Index", row_index)
        c2.metric("Base Value (avg prediction)", f"{base_value:.4f}")
        c3.metric("Model Output for This Row", f"{prediction:.4f}")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**SHAP Waterfall — Feature Contributions**")
        st.caption("Each bar shows how much a feature pushed the prediction above or below the baseline.")
        _render_waterfall(row_shap, row_data, feature_names, base_value, prediction)

    with col_right:
        st.markdown("**Feature Values for This Row**")
        st.caption("The actual input values that produced this prediction.")
        _render_row_table(row_data, row_shap, feature_names)

    st.divider()

    st.markdown("**Feature Dependence Plot**")
    st.caption(
        "Shows how a single feature's value relates to its SHAP impact "
        "across all rows in the dataset."
    )
    selected_feature = st.selectbox("Choose a feature", options=feature_names, index=0)
    _render_dependence(shap_values, df, feature_names, selected_feature)


def _render_waterfall(row_shap, row_data, feature_names, base_value, prediction):
    indices = np.argsort(np.abs(row_shap))[::-1][:12]
    labels  = [f"{feature_names[i]} = {row_data.iloc[i]:.3g}" for i in indices]
    values  = [row_shap[i] for i in indices]
    colors  = ["#2ECC71" if v >= 0 else "#E74C3C" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dot", line_color="gray", line_width=1)
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="SHAP value (impact on prediction)",
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="#111",
        paper_bgcolor="#111",
        font=dict(color="#EEE"),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_row_table(row_data, row_shap, feature_names):
    table_df = pd.DataFrame({
        "feature": feature_names,
        "value":   row_data.values,
        "shap":    row_shap,
    })
    table_df["shap"]  = table_df["shap"].round(5)
    table_df["value"] = table_df["value"].round(5)
    table_df = table_df.reindex(table_df["shap"].abs().sort_values(ascending=False).index)

    st.dataframe(
        table_df,
        hide_index=True,
        use_container_width=True,
        height=380,
        column_config={
            "shap":  st.column_config.NumberColumn("SHAP Contribution", format="%.5f"),
            "value": st.column_config.NumberColumn("Feature Value",     format="%.5f"),
        },
    )


def _render_dependence(shap_values, df, feature_names, selected_feature):
    feat_idx    = feature_names.index(selected_feature)
    feat_values = df[selected_feature].values
    feat_shap   = shap_values[:, feat_idx]

    fig = go.Figure(go.Scatter(
        x=feat_values,
        y=feat_shap,
        mode="markers",
        marker=dict(
            color=feat_shap,
            colorscale=[[0, "#E74C3C"], [0.5, "#888"], [1, "#2ECC71"]],
            size=5,
            opacity=0.7,
            showscale=True,
            colorbar=dict(title="SHAP"),
        ),
        hovertemplate=f"{selected_feature}: %{{x:.3f}}<br>SHAP: %{{y:.4f}}<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color="gray", line_width=1)
    fig.update_layout(
        xaxis_title=selected_feature,
        yaxis_title=f"SHAP value for {selected_feature}",
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="#111",
        paper_bgcolor="#111",
        font=dict(color="#EEE"),
        height=320,
    )
    st.plotly_chart(fig, use_container_width=True)
