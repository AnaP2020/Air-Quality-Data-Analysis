# src/load_annual_to_mysql.py
# Purpose: Load annual_raw.csv into MySQL using pandas (portable).
#
# Run from the project root: python -m src.load_annual_to_mysql

from pathlib import Path
import pandas as pd
from src.db import get_engine

CSV_PATH = Path(__file__).parent.parent / "data" / "processed" / "annual_raw.csv"


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    print(f"Loading {CSV_PATH.name}...")
    df = pd.read_csv(CSV_PATH, na_values="\\N")
    print(f"  {len(df):,} rows × {df.shape[1]} columns")

    engine = get_engine()
    df.to_sql(
        "annual_raw",
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=5000,
    )

    with engine.connect() as conn:
        from sqlalchemy import text
        n = conn.execute(text("SELECT COUNT(*) FROM annual_raw")).scalar()

    print(f"\nLoaded {n:,} rows into annual_raw")


if __name__ == "__main__":
    main()