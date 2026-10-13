"""Export the 2022–2023 test set + model predictions to app_data/.

Run once. The Streamlit app reads the resulting CSV and never touches MySQL.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import r2_score, mean_squared_error

from src.db import get_engine

OUT_DIR = Path("app_data")
OUT_DIR.mkdir(exist_ok=True)

# 1. Load the full view (82,754 rows — fast)
df = pd.read_sql("SELECT * FROM pm25_with_weather_ext", get_engine())

# 2. Recompute cyclical month features exactly as the training notebook did
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# 3. Keep only the temporal test set (2022–2023)
test = df[df["year"] >= 2022].copy()
print(f"Test rows: {len(test):,}")

# 4. Load the frozen pipeline and predict
#    It handles scaling + one-hot encoding internally — we pass raw columns.
pipeline = joblib.load("models/xgb_pm25_with_weather.joblib")
test["pm25_pred"] = pipeline.predict(test)

# 5. Sanity check — these must match the notebook
print(f"Test R²:   {r2_score(test['pm25'], test['pm25_pred']):.3f}  (expected ≈ 0.710)")
print(f"Test RMSE: {np.sqrt(mean_squared_error(test['pm25'], test['pm25_pred'])):.3f}  (expected ≈ 3.691)")

# 6. Save
out = OUT_DIR / "test_predictions.csv"
test.to_csv(out, index=False)
print(f"\nWrote {len(test):,} rows × {test.shape[1]} cols to {out}")
print(f"Columns: {test.columns.tolist()}")