import streamlit as st
from core.loader import load_model, load_dataset, validate_compatibility
from core.explainer import compute_shap
from components.global_view import render_global_view
from components.local_view import render_local_view
from components.predictor import render_predictor

# --- PAGE CONFIG -------------------------------------------------------
st.set_page_config(
    page_title="ML Explainability Tool",
    page_icon="🔍",
    layout="wide",
)

# --- SESSION STATE DEFAULTS --------------------------------------------
for key in ["model", "df", "shap_values", "explainer", "feature_names"]:
    if key not in st.session_state:
        st.session_state[key] = None

# --- SIDEBAR -----------------------------------------------------------
with st.sidebar:
    st.title("🔍 ML Explainability")
    st.caption("Upload your model and dataset to explore why it predicts what it predicts.")
    st.divider()

    st.subheader("1 — Upload Model")
    model_file = st.file_uploader(
        "Trained model (.pkl)",
        type=["pkl"],
        help="Supported: LightGBM, RandomForest, ExtraTrees, GradientBoosting, XGBoost (sklearn API)",
    )

    st.subheader("2 — Upload Dataset")
    data_file = st.file_uploader(
        "Feature dataset (.csv)",
        type=["csv"],
        help="Upload the dataset your model was trained on. Include only feature columns — no target column.",
    )

    st.divider()
    use_sample = st.checkbox("Use sample demo data instead", value=False)

    st.divider()
    analyze_btn = st.button("⚡ Run Explainability Analysis", use_container_width=True)

    if st.session_state["shap_values"] is not None:
        st.divider()
        st.subheader("Navigate")
        page = st.radio(
            "View",
            options=["🌐 Global View", "🔬 Local View", "🎯 Custom Prediction"],
            label_visibility="collapsed",
        )
    else:
        page = "🌐 Global View"

# --- MAIN HEADER -------------------------------------------------------
st.title("ML Explainability Tool")
st.markdown(
    "Upload any scikit-learn compatible model and a CSV dataset to understand "
    "**why** your model makes the predictions it does."
)
st.divider()

# --- LOAD & ANALYZE ----------------------------------------------------
if analyze_btn:
    if use_sample:
        model, model_error = load_model(None, use_sample=True)
        df, data_error = load_dataset(None, use_sample=True)
    else:
        if not model_file or not data_file:
            st.error("Please upload both a model file and a dataset, or check 'Use sample demo data'.")
            st.stop()
        model, model_error = load_model(model_file)
        df, data_error = load_dataset(data_file)

    if model_error:
        st.error(f"Model loading failed: {model_error}")
        st.stop()
    if data_error:
        st.error(f"Dataset loading failed: {data_error}")
        st.stop()

    compat_error = validate_compatibility(model, df)
    if compat_error:
        st.error(f"Compatibility error: {compat_error}")
        st.stop()

    with st.spinner("Computing SHAP values — this may take a moment for large datasets..."):
        shap_values, explainer, shap_error = compute_shap(model, df)

    if shap_error:
        st.error(f"SHAP computation failed: {shap_error}")
        st.stop()

    st.session_state["model"] = model
    st.session_state["df"] = df
    st.session_state["shap_values"] = shap_values
    st.session_state["explainer"] = explainer
    st.session_state["feature_names"] = list(df.columns)

    row_note = ""
    if hasattr(df, "_was_capped") and df._was_capped:
        row_note = " (dataset capped at 5,000 rows for SHAP performance)"

    st.success(f"✅ Analysis complete — {len(df):,} rows × {len(df.columns)} features{row_note}")
    st.rerun()

# --- RENDER PAGE -------------------------------------------------------
if st.session_state["shap_values"] is None:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1**\nUpload your trained `.pkl` model in the sidebar.")
    with col2:
        st.info("**Step 2**\nUpload the feature dataset (`.csv`) the model was trained on.")
    with col3:
        st.info("**Step 3**\nClick **Run Explainability Analysis** and explore the results.")

    st.markdown("---")
    st.markdown(
        "**No model yet?** Check the *'Use sample demo data'* box in the sidebar to "
        "try the tool with a pre-built LightGBM earthquake model."
    )
else:
    model         = st.session_state["model"]
    df            = st.session_state["df"]
    shap_values   = st.session_state["shap_values"]
    explainer     = st.session_state["explainer"]
    feature_names = st.session_state["feature_names"]

    if page == "🌐 Global View":
        render_global_view(shap_values, df, feature_names)
    elif page == "🔬 Local View":
        render_local_view(shap_values, df, feature_names, explainer)
    elif page == "🎯 Custom Prediction":
        render_predictor(model, df, feature_names, explainer)
