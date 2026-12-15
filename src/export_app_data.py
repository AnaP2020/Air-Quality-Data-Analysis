# src/export_app_data.py
# Purpose: Export the two full tables the Streamlit app reads.
# Output: app_data/pm25_monthly_ext.csv, app_data/pm25_with_weather_ext.csv

from pathlib import Path

import pandas as pd

from src.db import get_engine

OUT_DIR = Path(__file__).parent.parent / "app_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def export_table(table: str) -> None:
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(f"SELECT * FROM {table}", conn)

    out_path = OUT_DIR / f"{table}.csv"
    df.to_csv(out_path, index=False)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  {out_path.name}  —  {len(df):>7,} rows × {df.shape[1]} cols  —  {size_mb:.1f} MB")


def main() -> None:
    print(f"Exporting app data to: {OUT_DIR}\n")
    export_table("pm25_monthly_ext")
    export_table("pm25_with_weather_ext")
    print("\nDone.")


if __name__ == "__main__":
    main()