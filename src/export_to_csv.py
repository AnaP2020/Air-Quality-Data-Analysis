# src/export_to_csv.py
# Purpose: Export the raw annual Parquet to CSV for MySQL loading.
# Renames columns to snake_case for clean SQL downstream.

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load raw
annual = pd.read_parquet(DATA_DIR / "annual.parquet")

# Drop binary geometry column (we have lon/lat)
annual = annual.drop(columns=["geometry"])

# Rename to snake_case
rename_map = {
    "Air.Quality.Station.EoI.Code": "station_id",
    "Countrycode": "country",
    "year": "year",
    "NO2": "no2",
    "O3_max8h_93.15": "o3_max8h",
    "O3": "o3",
    "PM10": "pm10",
    "PM10_90.41": "pm10_p90",
    "PM2.5": "pm25",
    "SO2": "so2",
    "cov.year.NO2": "cov_no2",
    "cov.year.O3_max8h_93.15": "cov_o3_max8h",
    "cov.year.O3": "cov_o3",
    "cov.year.PM10": "cov_pm10",
    "cov.year.PM10_90.41": "cov_pm10_p90",
    "cov.year.PM2.5": "cov_pm25",
    "cov.year.SO2": "cov_so2",
    "Station.Type": "station_type",
    "Station.Area": "station_area",
    "Longitude": "longitude",
    "Latitude": "latitude",
}
annual = annual.rename(columns=rename_map)

# Cast year to int (it's currently float because of NaN possibility)
annual["year"] = annual["year"].astype(int)

# Write CSV
out_path = OUT_DIR / "annual_raw.csv"
annual.to_csv(out_path, index=False, na_rep='\\N')
print(f"Wrote {len(annual)} rows to {out_path}")
print(f"Columns: {annual.columns.tolist()}")