# src/fetch_weather.py
# Purpose: Fetch daily weather data from Open-Meteo for a sample of consistent
#          stations and aggregate it to monthly values.
# Output: data/processed/weather_monthly.csv
#
# Design notes:
# - Resumable: re-running skips stations already in the CSV.
# - Incremental save: writes CSV after every station so Ctrl+C is safe.
# - Sampled fetch: fetches weather for a spatially-spread subset of stations
#   to stay within Open-Meteo's free-tier rate limits. The remaining stations
#   will be matched to their nearest weather neighbor in a separate step.
# - Retries on HTTP 429 with exponential backoff.

import time
from pathlib import Path
from sqlalchemy import text

import pandas as pd
import requests

from src.db import get_engine

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SLEEP_BETWEEN_CALLS = 5.0    # seconds — respect rate limits
MAX_RETRIES = 5               # how many times to retry on 429
RETRY_WAIT = 45               # initial wait (seconds) after a 429
TARGET_TOTAL = 60             # total stations to fetch weather for


def get_consistent_stations() -> pd.DataFrame:
    """Return station metadata for stations present in all 9 years."""
    query = text("""
        WITH station_years AS (
            SELECT station_id, region,
                   COUNT(DISTINCT year) AS years_present
            FROM pm25_analysis
            GROUP BY station_id, region
        )
        SELECT 
            a.station_id,
            a.region,
            a.country,
            AVG(a.latitude)  AS latitude,
            AVG(a.longitude) AS longitude
        FROM pm25_analysis a
        JOIN station_years sy
          ON a.station_id = sy.station_id AND a.region = sy.region
        WHERE sy.years_present = 9
        GROUP BY a.station_id, a.region, a.country
        ORDER BY a.region, a.station_id
    """)
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


def fetch_weather_for_station(lat: float, lon: float,
                              start: str = "2015-01-01",
                              end: str = "2023-12-31") -> pd.DataFrame:
    """Fetch daily weather from Open-Meteo and aggregate to monthly.

    Retries on HTTP 429 (rate limit) with increasing backoff.
    Returns a DataFrame with one row per (year, month).
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": [
            "temperature_2m_mean",
            "wind_speed_10m_mean",
            "precipitation_sum",
            "relative_humidity_2m_mean",
            "pressure_msl_mean",
        ],
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }

    for attempt in range(MAX_RETRIES):
        r = requests.get(url, params=params, timeout=60)

        if r.status_code == 429:
            wait = RETRY_WAIT * (attempt + 1)
            print(f"    rate-limited (429), waiting {wait}s...")
            time.sleep(wait)
            continue

        r.raise_for_status()
        break
    else:
        r.raise_for_status()

    data = r.json()
    daily = data["daily"]
    df = pd.DataFrame({
        "date":     pd.to_datetime(daily["time"]),
        "temp":     daily["temperature_2m_mean"],
        "wind":     daily["wind_speed_10m_mean"],
        "precip":   daily["precipitation_sum"],
        "humidity": daily["relative_humidity_2m_mean"],
        "pressure": daily["pressure_msl_mean"],
    })

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    monthly = df.groupby(["year", "month"]).agg(
        temp_mean     = ("temp", "mean"),
        wind_mean     = ("wind", "mean"),
        precip_sum    = ("precip", "sum"),
        humidity_mean = ("humidity", "mean"),
        pressure_mean = ("pressure", "mean"),
    ).reset_index()

    return monthly


def load_existing() -> pd.DataFrame:
    """Load already-fetched weather data if the CSV exists."""
    path = DATA_DIR / "weather_monthly.csv"
    if path.exists():
        return pd.read_csv(path, na_values="\\N")
    return pd.DataFrame()


if __name__ == "__main__":
    stations_full = get_consistent_stations()
    print(f"Total consistent stations: {len(stations_full)}")

    # Resume: figure out what's already done
    existing = load_existing()
    if not existing.empty:
        done_ids = set(existing["station_id"].unique())
        print(f"Already have weather for {len(done_ids)} stations.")
        all_weather = [existing]
    else:
        done_ids = set()
        all_weather = []

    # Sample well-spread stations to keep API calls manageable.
    needed_new = max(0, TARGET_TOTAL - len(done_ids))
    remaining_full = stations_full[~stations_full["station_id"].isin(done_ids)]

    if needed_new >= len(remaining_full):
        remaining = remaining_full
    else:
        step = len(remaining_full) / needed_new
        indices = [int(i * step) for i in range(needed_new)]
        remaining = remaining_full.iloc[indices].copy()

    print(f"Sampling {len(remaining)} more stations (target total: {TARGET_TOTAL}).")
    print(f"Rate: 1 call every {SLEEP_BETWEEN_CALLS}s. "
          f"Estimated time: ~{len(remaining) * SLEEP_BETWEEN_CALLS / 60:.1f} min.\n")

    out_path = DATA_DIR / "weather_monthly.csv"
    errors = []

    for i, row in remaining.iterrows():
        station_id = row["station_id"]
        try:
            weather = fetch_weather_for_station(row["latitude"], row["longitude"])
            weather.insert(0, "station_id", station_id)
            all_weather.append(weather)

            # Save immediately after each station — resume-safe
            combined = pd.concat(all_weather, ignore_index=True)
            combined.to_csv(out_path, index=False, na_rep="\\N")

            n_done = combined["station_id"].nunique()
            print(f"  [{n_done:3d}/{TARGET_TOTAL}] {station_id} — {len(weather)} months (saved)")

        except Exception as e:
            errors.append((station_id, str(e)))
            print(f"  [ err ] {station_id} — ERROR: {str(e)[:80]}")

        time.sleep(SLEEP_BETWEEN_CALLS)

    # Final summary
    final = pd.concat(all_weather, ignore_index=True) if all_weather else pd.DataFrame()
    n_stations = final["station_id"].nunique() if not final.empty else 0

    print("\n" + "=" * 60)
    print("FETCH COMPLETE")
    print("=" * 60)
    print(f"Stations with weather: {n_stations}/{TARGET_TOTAL}")
    print(f"Errors this run:       {len(errors)}")
    print(f"Total rows:            {len(final):,}")
    print(f"Saved to:              {out_path}")