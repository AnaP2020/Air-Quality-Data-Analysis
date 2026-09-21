# src/export_to_csv.py
# Purpose: Export the raw EEA air quality Parquet files to CSV for MySQL loading.
# Renames columns to snake_case for clean SQL downstream.
# Handles both annual and monthly aggregates.

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def export(parquet_name: str, csv_name: str, coverage_prefix: str) -> None:
    """Load a Parquet file, rename columns, and write a CSV ready for MySQL."""
    df = pd.read_parquet(DATA_DIR / parquet_name)

    # Drop binary geometry column (we have lon/lat separately)
    df = df.drop(columns=["geometry"])

    # Cast category columns to string for consistent CSV output
    for col in ["Station.Type", "Station.Area"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # Base rename map (identical for annual and monthly)
    rename_map = {
        "Air.Quality.Station.EoI.Code": "station_id",
        "Countrycode": "country",
        "year": "year",
        "month": "month",
        "NO2": "no2",
        "O3_max8h_93.15": "o3_max8h",
        "O3": "o3",
        "PM10": "pm10",
        "PM10_90.41": "pm10_p90",
        "PM2.5": "pm25",
        "SO2": "so2",
        "Station.Type": "station_type",
        "Station.Area": "station_area",
        "Longitude": "longitude",
        "Latitude": "latitude",
    }
    # Coverage columns (prefix varies: "cov.year." vs "cov.month.")
    cov_map = {
        "NO2": "cov_no2",
        "O3_max8h_93.15": "cov_o3_max8h",
        "O3": "cov_o3",
        "PM10": "cov_pm10",
        "PM10_90.41": "cov_pm10_p90",
        "PM2.5": "cov_pm25",
        "SO2": "cov_so2",
    }
    for raw, clean in cov_map.items():
        rename_map[f"{coverage_prefix}{raw}"] = clean

    df = df.rename(columns=rename_map)

    # Cast year (and month if present) to int
    df["year"] = df["year"].astype(int)
    if "month" in df.columns:
        df["month"] = df["month"].astype(int)

    out_path = OUT_DIR / csv_name
    df.to_csv(out_path, index=False, na_rep="\\N")
    print(f"Wrote {len(df)} rows to {out_path}")
    print(f"Columns: {df.columns.tolist()}")


if __name__ == "__main__":
    export("annual.parquet", "annual_raw.csv", coverage_prefix="cov.year.")
    print()
    export("monthly.parquet", "monthly_raw.csv", coverage_prefix="cov.month.")