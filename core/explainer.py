import shap
import numpy as np
import pandas as pd


_TREE_MODELS = {
    "LGBMClassifier", "LGBMRegressor",
    "RandomForestClassifier", "RandomForestRegressor",
    "ExtraTreesClassifier", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "XGBClassifier", "XGBRegressor",
    "DecisionTreeClassifier", "DecisionTreeRegressor",
    "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
}

_LINEAR_MODELS = {
    "LinearRegression", "LogisticRegression",
    "Ridge", "Lasso", "ElasticNet",
}


def compute_shap(model, df: pd.DataFrame):
    """
    Auto-select the right SHAP explainer and compute values.

    Returns (shap_values, explainer, error_message).
    shap_values is always a 2-D array (n_samples, n_features).
    For binary/multi-class classifiers the class-1 slice is returned.
    """
    try:
        model_type = type(model).__name__

        if model_type in _TREE_MODELS:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(df)

        elif model_type in _LINEAR_MODELS:
            explainer = shap.LinearExplainer(model, df)
            shap_values = explainer.shap_values(df)

        else:
            # KernelExplainer: use predict_proba for classifiers so SHAP values
            # reflect probability changes rather than discrete label flips.
            background = shap.sample(df, min(100, len(df)))
            predict_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(df)

        # Classifiers return a list — one array per class.
        # We keep class 1 (positive class for binary; first non-baseline class otherwise).
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        return shap_values, explainer, None

    except Exception as e:
        return None, None, str(e)


def get_expected_value(explainer) -> float:
    """
    Return the scalar baseline expected value.
    Handles single-output and multi-output (binary classifier) explainers.
    """
    ev = explainer.expected_value
    if hasattr(ev, "__len__"):
        return float(ev[1])
    return float(ev)
