# src/era5_to_stations.py
# Purpose: Interpolate ERA5 gridded weather data to PM2.5 station coordinates.
# Output: data/processed/weather_era5.csv
#
# Notes:
# - CDS returns two NetCDF files:
#     era5_meteo.nc  — t2m, d2m, u10, v10, sp  (averaged variables)
#     era5_precip.nc — tp                       (accumulated precipitation)
#   The names differ from what CDS labels them ("avgad" / "avgua") because
#   the actual content doesn't match the labels.
# - Merges them, converts units, and interpolates to station lat/lon.
# - One row per (station_id, year, month).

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
    """Load the PM2.5 station coordinates (mainland Europe only)."""
    query = """
        SELECT DISTINCT station_id, latitude, longitude
        FROM pm25_analysis
    """
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


def load_era5() -> xr.Dataset:
    """Load and merge the two CDS ERA5 files into one dataset."""
    meteo_ds = xr.open_dataset(RAW_DIR / "era5_meteo.nc", engine="netcdf4")
    precip_ds = xr.open_dataset(RAW_DIR / "era5_precip.nc", engine="netcdf4")

    # Rename 'valid_time' → 'time' for convenience
    meteo_ds = meteo_ds.rename({"valid_time": "time"})
    precip_ds = precip_ds.rename({"valid_time": "time"})

    # Snap both to month-start (the two files differ by 6 hours)
    meteo_ds = meteo_ds.assign_coords(time=meteo_ds.time.dt.floor("D"))
    precip_ds = precip_ds.assign_coords(time=precip_ds.time.dt.floor("D"))

    # Merge on time, lat, lon
    ds = xr.merge([meteo_ds, precip_ds], join="inner")
    return ds



def convert_units(ds: xr.Dataset) -> xr.Dataset:
    """Convert ERA5 native units to human-readable ones.

    ERA5 monthly 'tp' (total precipitation) is the average daily
    accumulation over the month, in meters of water equivalent
    (source: Copernicus CDS parameter documentation). To convert to
    monthly total in millimetres:
        tp [m/day] × 1000 [mm/m] × days_in_month = mm/month
    """
    days_in_month = ds["time"].dt.days_in_month
    return ds.assign(
        t2m_C=ds["t2m"] - 273.15,
        d2m_C=ds["d2m"] - 273.15,
        wind_speed=np.sqrt(ds["u10"]**2 + ds["v10"]**2),
        sp_hPa=ds["sp"] / 100,
        tp_mm=ds["tp"] * 1000 * days_in_month,
    )


def interpolate_to_stations(ds: xr.Dataset, stations: pd.DataFrame) -> pd.DataFrame:
    """Interpolate each ERA5 variable to station coordinates."""
    # Build a "station" coordinate holding the station lats/lons
    stations_da = xr.Dataset(
        {
            "lat": ("station", stations["latitude"].values),
            "lon": ("station", stations["longitude"].values),
        }
    )

    # Variables to interpolate
    interp = ds[["t2m_C", "d2m_C", "wind_speed", "sp_hPa", "tp_mm"]].interp(
        latitude=stations_da["lat"],
        longitude=stations_da["lon"],
        method="linear",
    )

    # Convert to long-format DataFrame
    df = interp.to_dataframe().reset_index()
    df = df.rename(columns={"time": "date"})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Map the "station" integer index to actual station_id
    df["station_id"] = stations["station_id"].values[df["station"].values]

    # Select and rename final columns
    df = df[[
        "station_id", "year", "month",
        "t2m_C", "d2m_C", "wind_speed", "sp_hPa", "tp_mm",
    ]].rename(columns={
        "t2m_C": "temp_mean",
        "d2m_C": "dewpoint_mean",
        "wind_speed": "wind_mean",
        "sp_hPa": "pressure_mean",
        "tp_mm": "precip_sum",
    })

    return df


def main() -> None:
    print("Loading stations...")
    stations = get_stations()
    print(f"  {len(stations)} stations")

    print("\nLoading ERA5 data...")
    ds = load_era5()
    print(f"  Dimensions: {dict(ds.sizes)}")
    print(f"  Variables:  {list(ds.data_vars)}")

    print("\nConverting units...")
    ds = convert_units(ds)

    print("\nInterpolating to station coordinates...")
    df = interpolate_to_stations(ds, stations)
    print(f"  Result shape: {df.shape}")

    out_path = PROC_DIR / "weather_era5.csv"
    df.to_csv(out_path, index=False, na_rep="\\N")
    print(f"\nSaved to: {out_path}")

    print("\nSample:")
    print(df.head(8).to_string(index=False))

    print("\nNull counts per column:")
    print(df.isnull().sum().to_string())


if __name__ == "__main__":
    main()