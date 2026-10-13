"""Aggregate hourly EEA PM2.5 data to station-month features.

Produces three new features for the model:
  - pm25_daily_max       : highest daily mean within the month
  - pm25_days_above_30   : count of days with daily mean >= 30 µg/m³
  - pm25_hourly_std      : std dev of hourly PM2.5 within the month

Reads Parquet files in place with DuckDB (no full load into RAM).
Writes data/processed/hourly_features.csv.
"""
from pathlib import Path

import duckdb

COUNTRIES = [
    "PT", "ES", "FR", "DE", "IT", "PL", "SE", "FI", "NO", "GB", "RO", "TR",
    "BE", "NL", "CZ", "SK", "AT", "GR", "BA", "MK", "RS", "XK",
]

HOURLY_ROOT = Path("data/raw/hourly")
OUT_PATH = Path("data/processed/hourly_features.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# --- Build file list ------------------------------------------------------

files = []
for cc in COUNTRIES:
    matches = list(HOURLY_ROOT.glob(f"airquality*/{cc}/*.parquet"))
    if not matches:
        print(f"WARNING: no file found for {cc}")
    files.extend(str(p) for p in matches)

print(f"Found {len(files)} parquet files across {len(COUNTRIES)} countries")
print("Running aggregation (this may take 5-15 minutes)...")

# --- Query ----------------------------------------------------------------

con = duckdb.connect()

query = """
WITH valid_hourly AS (
    SELECT
        "Air.Quality.Station.EoI.Code" AS station_id,
        "Start"                        AS ts,
        "PM2.5"                        AS pm25
    FROM read_parquet($files)
    WHERE "PM2.5" IS NOT NULL
      AND "Validity_PM2.5" = 1
      AND COALESCE("filled_PM2.5", FALSE) = FALSE
),
daily AS (
    SELECT
        station_id,
        CAST(ts AS DATE) AS day,
        AVG(pm25) AS daily_mean
    FROM valid_hourly
    GROUP BY station_id, day
    HAVING COUNT(*) >= 18
),
daily_monthly AS (
    SELECT
        station_id,
        EXTRACT(YEAR FROM day)  AS year,
        EXTRACT(MONTH FROM day) AS month,
        MAX(daily_mean) AS pm25_daily_max,
        SUM(CASE WHEN daily_mean >= 30 THEN 1 ELSE 0 END) AS pm25_days_above_30
    FROM daily
    GROUP BY station_id, year, month
),
hourly_monthly AS (
    SELECT
        station_id,
        EXTRACT(YEAR FROM ts)  AS year,
        EXTRACT(MONTH FROM ts) AS month,
        STDDEV_POP(pm25) AS pm25_hourly_std
    FROM valid_hourly
    GROUP BY station_id, year, month
)
SELECT
    d.station_id,
    CAST(d.year AS INTEGER)  AS year,
    CAST(d.month AS INTEGER) AS month,
    LEAST(d.pm25_daily_max, 300)  AS pm25_daily_max,
    d.pm25_days_above_30,
    LEAST(h.pm25_hourly_std, 100) AS pm25_hourly_std
FROM daily_monthly d
JOIN hourly_monthly h
  ON d.station_id = h.station_id AND d.year = h.year AND d.month = h.month
ORDER BY d.station_id, d.year, d.month
"""

result = con.execute(query, {"files": files}).df()

# --- Diagnostics ----------------------------------------------------------

print(f"\nRows produced: {len(result):,}")
print(f"Unique stations: {result['station_id'].nunique():,}")
print(f"Year range: {result['year'].min()}-{result['year'].max()}")
print(f"\nFeature summary (after cap):")
print(result[["pm25_daily_max", "pm25_days_above_30", "pm25_hourly_std"]].describe().round(2).to_string())

# --- Lag features by one month --------------------------------------------
# The model predicts month M. At that point, month M's hourly aggregates
# don't exist yet — only month M-1's do. Shift so each row contains the
# PREVIOUS month's features.

result = result.sort_values(["station_id", "year", "month"]).copy()

for col in ["pm25_daily_max", "pm25_days_above_30", "pm25_hourly_std"]:
    result[col] = result.groupby("station_id")[col].shift(1)

# Drop rows with no prior month (first month per station)
before = len(result)
result = result.dropna(subset=["pm25_daily_max", "pm25_days_above_30", "pm25_hourly_std"])
after = len(result)
print(f"Dropped {before - after:,} rows with no prior month")
print(f"Final rows: {after:,}")

# --- Save -----------------------------------------------------------------

result.to_csv(OUT_PATH, index=False)
print(f"\nWrote {OUT_PATH}")
print(f"Size: {OUT_PATH.stat().st_size / 1024:.0f} KB")