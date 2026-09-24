# src/load_blh_to_mysql.py
# Purpose: Load weather_blh.csv into MySQL as the weather_blh table.
#          Uses pandas + SQLAlchemy for portability.
#
# Run from the project root: python -m src.load_blh_to_mysql

from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.db import get_engine

CSV_PATH = Path(__file__).parent.parent / "data" / "processed" / "weather_blh.csv"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    print(f"Loading {CSV_PATH.name}...")
    df = pd.read_csv(CSV_PATH, na_values="\\N")
    print(f"  {len(df):,} rows × {df.shape[1]} columns")

    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS weather_blh"))
        conn.execute(text("""
            CREATE TABLE weather_blh (
                station_id  VARCHAR(20) NOT NULL,
                year        SMALLINT    NOT NULL,
                month       TINYINT     NOT NULL,
                blh_mean    DOUBLE,
                PRIMARY KEY (station_id, year, month)
            )
        """))

    df.to_sql(
        "weather_blh",
        con=engine,
        if_exists="append",
        index=False,
        chunksize=5000,
    )

    with engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM weather_blh")).scalar()

    print(f"\nLoaded {n:,} rows into weather_blh")


if __name__ == "__main__":
    main()