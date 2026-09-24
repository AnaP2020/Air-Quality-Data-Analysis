# src/era5_blh_to_stations.py
# Purpose: Interpolate ERA5 boundary layer height (blh) to PM2.5 station
#          coordinates. Mirrors the structure of era5_to_stations.py.
# Output: data/processed/weather_blh.csv

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.db import get_engine

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def get_stations() -> pd.DataFrame:
    """Load the PM2.5 station coordinates (5-region dataset)."""
    query = """
        SELECT DISTINCT station_id, latitude, longitude
        FROM pm25_analysis
    """
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


def load_blh() -> xr.Dataset:
    """Load the ERA5 boundary layer height file."""
    ds = xr.open_dataset(RAW_DIR / "era5_blh.nc", engine="netcdf4")
    # Rename valid_time → time for consistency
    if "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    # Snap to month-start
    ds = ds.assign_coords(time=ds.time.dt.floor("D"))
    return ds


def interpolate_to_stations(ds: xr.Dataset, stations: pd.DataFrame) -> pd.DataFrame:
    """Interpolate blh to station coordinates."""
    stations_da = xr.Dataset({
        "lat": ("station", stations["latitude"].values),
        "lon": ("station", stations["longitude"].values),
    })

    interp = ds[["blh"]].interp(
        latitude=stations_da["lat"],
        longitude=stations_da["lon"],
        method="linear",
    )

    df = interp.to_dataframe().reset_index()
    df = df.rename(columns={"time": "date"})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["station_id"] = stations["station_id"].values[df["station"].values]

    df = df[["station_id", "year", "month", "blh"]].rename(
        columns={"blh": "blh_mean"}
    )
    return df


def main() -> None:
    print("Loading stations...")
    stations = get_stations()
    print(f"  {len(stations)} stations")

    print("\nLoading ERA5 boundary layer height...")
    ds = load_blh()
    print(f"  Dimensions: {dict(ds.sizes)}")
    print(f"  Variables:  {list(ds.data_vars)}")

    print("\nInterpolating to station coordinates...")
    df = interpolate_to_stations(ds, stations)
    print(f"  Result shape: {df.shape}")

    out_path = PROC_DIR / "weather_blh.csv"
    df.to_csv(out_path, index=False, na_rep="\\N")
    print(f"\nSaved to: {out_path}")

    print("\nSample:")
    print(df.head(8).to_string(index=False))

    print("\nSummary statistics:")
    print(df["blh_mean"].describe().round(2).to_string())

    print("\nNull counts:")
    print(df.isnull().sum().to_string())


if __name__ == "__main__":
    main()