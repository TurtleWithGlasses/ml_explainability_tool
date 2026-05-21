# ML Explainability Tool

Upload any scikit-learn compatible model and a CSV dataset to understand
**why** your model makes the predictions it does — using SHAP values.

## Features

- **Global View** — which features drive predictions across the entire dataset
- **Local View** — why did the model predict this specific value for one row?
- **Custom Prediction** — enter your own values and get a live prediction with explanation
- SHAP Waterfall, Beeswarm, Bar, and Dependence plots
- Supports LightGBM, RandomForest, ExtraTrees, GradientBoosting, XGBoost
- Built-in demo with a synthetic seismic risk dataset

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/TurtleWithGlasses/ml_explainability_tool.git
cd ml_explainability_tool
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate      # macOS / Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate sample demo data (optional — pre-generated files included)
```bash
python sample_data/generate_sample.py
```

### 5. Run the app
```bash
streamlit run app.py
```

## How to Use

**With your own model:**
1. Export your trained model: `import joblib; joblib.dump(model, "model.pkl")`
2. Save your feature dataset (no target column): `df.to_csv("features.csv", index=False)`
3. Upload both files in the sidebar and click **Run Explainability Analysis**

**With the demo:**
- Check *"Use sample demo data"* in the sidebar and click **Run Explainability Analysis**

## Project Structure

```
ml_explainability_tool/
│
├── app.py                      ← Main app, navigation, session state
├── core/
│   ├── loader.py               ← Model & dataset loading + validation
│   └── explainer.py            ← SHAP computation (auto-selects explainer)
├── components/
│   ├── global_view.py          ← Feature importance + beeswarm
│   ├── local_view.py           ← Waterfall + dependence plots per row
│   └── predictor.py            ← Custom input form + live prediction
├── sample_data/
│   ├── generate_sample.py      ← Run to regenerate demo model + dataset
│   ├── sample_model.pkl        ← Pre-trained LightGBM demo model
│   └── sample_data.csv         ← Synthetic seismic risk features (1,000 rows)
├── requirements.txt
└── README.md
```

## How SHAP Works

SHAP (SHapley Additive exPlanations) assigns each feature a value that
represents its contribution to a specific prediction.

- **Positive SHAP** → this feature pushed the prediction **up**
- **Negative SHAP** → this feature pushed the prediction **down**
- **Base value** → what the model would predict with no information (dataset average)
- **Prediction = base value + sum of all SHAP values**

## Supported Models

| Model | Explainer Used | Speed |
|---|---|---|
| LightGBM | TreeExplainer | Fast |
| RandomForest | TreeExplainer | Fast |
| ExtraTrees | TreeExplainer | Fast |
| GradientBoosting | TreeExplainer | Fast |
| XGBoost | TreeExplainer | Fast |
| LinearRegression / LogisticRegression | LinearExplainer | Fast |
| Any other sklearn model | KernelExplainer (predict_proba) | Slow |

## Tech Stack

- **Python** — core language
- **Streamlit** — web app framework
- **SHAP** — explainability engine
- **Plotly** — interactive charts
- **Matplotlib** — SHAP beeswarm plot
- **LightGBM / scikit-learn** — model support
