# src/load_weather_to_mysql.py
# Purpose: Load weather_era5.csv into MySQL using pandas (portable).
#
# Run from the project root: python -m src.load_weather_to_mysql

from pathlib import Path
import pandas as pd
from sqlalchemy import text
from src.db import get_engine

CSV_PATH = Path(__file__).parent.parent / "data" / "processed" / "weather_era5.csv"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    print(f"Loading {CSV_PATH.name}...")
    df = pd.read_csv(CSV_PATH, na_values="\\N")
    print(f"  {len(df):,} rows × {df.shape[1]} columns")

    engine = get_engine()
    df.to_sql(
        "weather_era5",
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=5000,
    )

    with engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM weather_era5")).scalar()

    print(f"\nLoaded {n:,} rows into weather_era5")


if __name__ == "__main__":
    main()