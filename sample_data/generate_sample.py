"""
Run once to create the demo model and dataset:
    python sample_data/generate_sample.py

Outputs:
    sample_data/sample_model.pkl   — trained LightGBM (or RandomForest) classifier
    sample_data/sample_data.csv    — 1,000-row feature dataset, no target column
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from lightgbm import LGBMClassifier
    MODEL_NAME = "LGBMClassifier"
except ImportError:
    from sklearn.ensemble import RandomForestClassifier as LGBMClassifier
    MODEL_NAME = "RandomForestClassifier"

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

print("Generating synthetic seismic risk dataset...")

np.random.seed(42)
n = 1_000

data = {
    "magnitude":          np.random.exponential(scale=1.5, size=n) + 1.0,
    "depth_km":           np.random.exponential(scale=30,  size=n),
    "distance_to_fault":  np.abs(np.random.normal(50, 40, n)),
    "vs30":               np.random.normal(400, 150, n).clip(100, 1000),
    "prev_24h_events":    np.random.poisson(3,  n).astype(float),
    "prev_7d_events":     np.random.poisson(15, n).astype(float),
    "gnss_velocity_mm":   np.abs(np.random.normal(5, 3, n)),
    "inter_event_time":   np.random.exponential(12, n),
    "station_count":      np.random.randint(3, 50, n).astype(float),
    "gap_degrees":        np.random.uniform(30, 300, n),
}

df = pd.DataFrame(data)

risk = (
    0.4 * (df["magnitude"] / df["magnitude"].max()) +
    0.3 * (1 - df["depth_km"] / df["depth_km"].max()) +
    0.3 * (1 - df["distance_to_fault"] / df["distance_to_fault"].max())
)
target = (risk > risk.median()).astype(int)

X_train, X_test, y_train, y_test = train_test_split(df, target, test_size=0.2, random_state=42)

print(f"Training {MODEL_NAME}...")
kwargs = {"n_estimators": 100, "random_state": 42}
if MODEL_NAME == "LGBMClassifier":
    kwargs["verbose"] = -1
model = LGBMClassifier(**kwargs)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"Test accuracy: {acc:.2%}")

model_path = os.path.join(OUTPUT_DIR, "sample_model.pkl")
data_path  = os.path.join(OUTPUT_DIR, "sample_data.csv")

with open(model_path, "wb") as f:
    pickle.dump(model, f)
df.to_csv(data_path, index=False)

print(f"\nSaved model   -> {model_path}")
print(f"Saved dataset -> {data_path}")
print("\nRun the app and check 'Use sample demo data' in the sidebar.")
