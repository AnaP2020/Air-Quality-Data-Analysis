# experiments/countries/interpolate_weather_ext.py
# Purpose: Interpolate extended ERA5 data (meteo + precip + BLH) to the
#          extended 12-country station set.
#
# Output:
#   data/processed/weather_era5_ext.csv
#   data/processed/weather_blh_ext.csv

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sqlalchemy import text

from src.db import get_engine

RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
PROC_DIR = Path(__file__).parent.parent.parent / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def get_extended_stations() -> pd.DataFrame:
    """Return distinct station coordinates from the extended monthly view."""
    query = text("""
        SELECT DISTINCT station_id, latitude, longitude
        FROM pm25_monthly_ext
    """)
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


def load_and_merge_main() -> xr.Dataset:
    """Load meteo + precip files and merge."""
    meteo = xr.open_dataset(RAW_DIR / "era5_ext_meteo.nc", engine="netcdf4")
    precip = xr.open_dataset(RAW_DIR / "era5_ext_precip.nc", engine="netcdf4")

    # Rename valid_time → time
    if "valid_time" in meteo.coords:
        meteo = meteo.rename({"valid_time": "time"})
    if "valid_time" in precip.coords:
        precip = precip.rename({"valid_time": "time"})

    # Snap to month-start
    meteo = meteo.assign_coords(time=meteo.time.dt.floor("D"))
    precip = precip.assign_coords(time=precip.time.dt.floor("D"))

    return xr.merge([meteo, precip], join="inner")


def load_blh() -> xr.Dataset:
    """Load the extended BLH file."""
    ds = xr.open_dataset(RAW_DIR / "era5_ext_blh.nc", engine="netcdf4")
    if "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    ds = ds.assign_coords(time=ds.time.dt.floor("D"))
    return ds


def convert_main_units(ds: xr.Dataset) -> xr.Dataset:
    """Convert ERA5 native units to readable units."""
    days_in_month = ds["time"].dt.days_in_month
    return ds.assign(
        t2m_C=ds["t2m"] - 273.15,
        d2m_C=ds["d2m"] - 273.15,
        wind_speed=np.sqrt(ds["u10"]**2 + ds["v10"]**2),
        sp_hPa=ds["sp"] / 100,
        tp_mm=ds["tp"] * 1000 * days_in_month,
    )


def interpolate_main(ds: xr.Dataset, stations: pd.DataFrame) -> pd.DataFrame:
    stations_da = xr.Dataset({
        "lat": ("station", stations["latitude"].values),
        "lon": ("station", stations["longitude"].values),
    })
    interp = ds[["t2m_C", "d2m_C", "wind_speed", "sp_hPa", "tp_mm"]].interp(
        latitude=stations_da["lat"],
        longitude=stations_da["lon"],
        method="linear",
    )
    df = interp.to_dataframe().reset_index()
    df = df.rename(columns={"time": "date"})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["station_id"] = stations["station_id"].values[df["station"].values]
    df = df[["station_id", "year", "month",
             "t2m_C", "d2m_C", "wind_speed", "sp_hPa", "tp_mm"]].rename(columns={
        "t2m_C": "temp_mean",
        "d2m_C": "dewpoint_mean",
        "wind_speed": "wind_mean",
        "sp_hPa": "pressure_mean",
        "tp_mm": "precip_sum",
    })
    return df


def interpolate_blh(ds: xr.Dataset, stations: pd.DataFrame) -> pd.DataFrame:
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
    df = df.rename(columns={"time": "date", "blh": "blh_mean"})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["station_id"] = stations["station_id"].values[df["station"].values]
    return df[["station_id", "year", "month", "blh_mean"]]


def main() -> None:
    print("Loading extended stations...")
    stations = get_extended_stations()
    print(f"  {len(stations)} stations")

    print("\nProcessing main weather variables...")
    ds = load_and_merge_main()
    print(f"  Dimensions: {dict(ds.sizes)}")
    ds = convert_main_units(ds)
    df_main = interpolate_main(ds, stations)
    out_main = PROC_DIR / "weather_era5_ext.csv"
    df_main.to_csv(out_main, index=False, na_rep="\\N")
    print(f"  Saved {len(df_main):,} rows to {out_main}")

    print("\nProcessing boundary layer height...")
    ds_blh = load_blh()
    print(f"  Dimensions: {dict(ds_blh.sizes)}")
    df_blh = interpolate_blh(ds_blh, stations)
    out_blh = PROC_DIR / "weather_blh_ext.csv"
    df_blh.to_csv(out_blh, index=False, na_rep="\\N")
    print(f"  Saved {len(df_blh):,} rows to {out_blh}")

    print("\nDone.")


if __name__ == "__main__":
    main()