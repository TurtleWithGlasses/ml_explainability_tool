import pickle
import joblib
import pandas as pd
import numpy as np
import os

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_data")
SAMPLE_MODEL_PATH = os.path.join(SAMPLE_DIR, "sample_model.pkl")
SAMPLE_DATA_PATH  = os.path.join(SAMPLE_DIR, "sample_data.csv")

MAX_ROWS = 5_000


def load_model(file, use_sample: bool = False):
    """
    Returns (model, error_message).
    Tries joblib first (preferred for sklearn objects), falls back to pickle.
    """
    try:
        if use_sample:
            with open(SAMPLE_MODEL_PATH, "rb") as f:
                model = pickle.load(f)
        else:
            try:
                model = joblib.load(file)
            except Exception:
                file.seek(0)
                model = pickle.load(file)
        return model, None
    except FileNotFoundError:
        return None, "Sample model not found. Run: python sample_data/generate_sample.py"
    except Exception as e:
        return None, f"Could not load model: {e}"


def load_dataset(file, use_sample: bool = False):
    """
    Returns (DataFrame, error_message).
    Drops non-numeric columns; caps at MAX_ROWS with a flag for the caller.
    """
    try:
        path = SAMPLE_DATA_PATH if use_sample else file
        df = pd.read_csv(path)

        non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            df = df.drop(columns=non_numeric)

        if df.empty:
            return None, "Dataset is empty after dropping non-numeric columns."

        if len(df) > MAX_ROWS:
            df = df.sample(MAX_ROWS, random_state=42).reset_index(drop=True)
            df._was_capped = True  # signal to app.py to show a note
        else:
            df._was_capped = False

        return df, None

    except FileNotFoundError:
        return None, "Sample dataset not found. Run: python sample_data/generate_sample.py"
    except Exception as e:
        return None, f"Could not load dataset: {e}"


def validate_compatibility(model, df: pd.DataFrame):
    """
    Returns an error string if the model cannot predict on df, else None.
    Only tests on 5 rows — sufficient to catch schema mismatches at startup.
    """
    if not hasattr(model, "predict"):
        return "Uploaded object has no predict method — is this a trained model?"
    try:
        model.predict(df.head(5))
    except Exception as e:
        return (
            f"Model cannot predict on this dataset: {e}\n\n"
            "Make sure the CSV contains only the feature columns the model was trained on, "
            "with no target column."
        )
    return None


def get_model_type(model) -> str:
    return type(model).__name__
