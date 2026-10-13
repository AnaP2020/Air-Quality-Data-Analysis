"""Compute regional pollutant ratios vs the European average.

Saves app_data/radar_ratios.csv for the radar visualization.
Run once. Ratios match the EDA notebook, page 50.
"""
from pathlib import Path

import pandas as pd

from src.db import get_engine

OUT_DIR = Path("app_data")
OUT_DIR.mkdir(exist_ok=True)

# 1. Load the monthly analysis view
df = pd.read_sql("SELECT * FROM pm25_monthly_ext", get_engine())
print(f"Loaded {len(df):,} rows from pm25_monthly_ext")

# 2. Compute region means and European mean
pollutants = ["pm25", "pm10", "so2", "no2", "o3"]

regional = df.groupby("region")[pollutants].mean()
european = df[pollutants].mean()

# 3. Ratios (region / Europe)
ratios = (regional / european).round(3)

print("\n=== RATIOS TO EUROPEAN AVERAGE ===")
print(ratios.to_string())
print("\n=== EUROPEAN BASELINE (µg/m³) ===")
print(european.round(2).to_string())

# 4. Save
out = OUT_DIR / "radar_ratios.csv"
ratios.to_csv(out)
print(f"\nWrote {out}")