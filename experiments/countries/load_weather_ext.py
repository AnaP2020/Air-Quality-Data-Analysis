# experiments/countries/load_weather_ext.py
# Purpose: Load extended weather_era5 CSV into MySQL as weather_era5_ext.

from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.db import get_engine

CSV_PATH = Path(__file__).parent.parent.parent / "data" / "processed" / "weather_era5_ext.csv"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    print(f"Loading {CSV_PATH.name}...")
    df = pd.read_csv(CSV_PATH, na_values="\\N")
    print(f"  {len(df):,} rows × {df.shape[1]} columns")

    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS weather_era5_ext"))
        conn.execute(text("""
            CREATE TABLE weather_era5_ext (
                station_id     VARCHAR(20) NOT NULL,
                year           SMALLINT    NOT NULL,
                month          TINYINT     NOT NULL,
                temp_mean      DOUBLE,
                dewpoint_mean  DOUBLE,
                wind_mean      DOUBLE,
                pressure_mean  DOUBLE,
                precip_sum     DOUBLE,
                PRIMARY KEY (station_id, year, month)
            )
        """))

    df.to_sql("weather_era5_ext", con=engine, if_exists="append",
              index=False, chunksize=5000)

    with engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM weather_era5_ext")).scalar()

    print(f"Loaded {n:,} rows into weather_era5_ext")


if __name__ == "__main__":
    main()