# src/export_dashboard_csvs.py
# Purpose: Export the data needed for the Tableau dashboard as CSVs.
# Output: 6 CSVs in data/processed/dashboard/
#
# These CSVs feed Tableau Public (which can't connect directly to MySQL
# from a browser-only environment).

from pathlib import Path

import pandas as pd

from src.db import get_engine

OUT_DIR = Path(__file__).parent.parent / "data" / "processed" / "dashboard"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def export(name: str, query: str) -> None:
    """Run a query, save result as CSV, and print summary."""
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    out_path = OUT_DIR / f"{name}.csv"
    df.to_csv(out_path, index=False)
    print(f"  {name}.csv  — {len(df):>6,} rows × {df.shape[1]} cols")


def main() -> None:
    print(f"Exporting dashboard CSVs to: {OUT_DIR}\n")

    # ------------------------------------------------------------
    # 1. Stations — for the map (Page 1)
    # ------------------------------------------------------------
    export("stations", """
        SELECT DISTINCT
            station_id,
            country,
            region,
            station_type,
            station_area,
            latitude,
            longitude
        FROM pm25_with_weather
    """)

    # ------------------------------------------------------------
    # 2. Regional KPI summary (Page 1 & 3)
    # ------------------------------------------------------------
    export("regional_kpis", """
        SELECT
            region,
            COUNT(DISTINCT station_id)      AS n_stations,
            COUNT(*)                        AS n_obs,
            ROUND(AVG(pm25), 2)             AS avg_pm25,
            ROUND(MIN(pm25), 2)             AS min_pm25,
            ROUND(MAX(pm25), 2)             AS max_pm25
        FROM pm25_with_weather
        GROUP BY region
    """)

    # ------------------------------------------------------------
    # 3. Monthly seasonal curves (Page 2)
    # ------------------------------------------------------------
    export("seasonal_curve", """
        SELECT
            region,
            month,
            ROUND(AVG(pm25), 2) AS avg_pm25,
            COUNT(*)            AS n_obs
        FROM pm25_with_weather
        GROUP BY region, month
        ORDER BY region, month
    """)

    # ------------------------------------------------------------
    # 4. Station type breakdown (Page 3)
    # ------------------------------------------------------------
    export("station_type_breakdown", """
        SELECT
            region,
            station_type,
            COUNT(*)                        AS n_obs,
            ROUND(AVG(pm25), 2)             AS avg_pm25,
            ROUND(STDDEV(pm25), 2)          AS std_pm25
        FROM pm25_with_weather
        WHERE station_type IS NOT NULL
        GROUP BY region, station_type
        ORDER BY region, station_type
    """)

    # ------------------------------------------------------------
    # 5. Yearly trend (Page 4)
    # ------------------------------------------------------------
    export("yearly_trend", """
        SELECT
            region,
            year,
            ROUND(AVG(pm25), 2) AS avg_pm25,
            COUNT(*)            AS n_obs
        FROM pm25_with_weather
        GROUP BY region, year
        ORDER BY region, year
    """)

    # ------------------------------------------------------------
    # 6. Model results (Page 5)
    # ------------------------------------------------------------
    # Hard-coded from notebook 03 output — these are model evaluation
    # metrics, not something we can re-query from MySQL.
    model_df = pd.DataFrame([
        {"model": "Linear Regression",  "test_rmse": 3.359, "test_mae": 2.509, "test_r2": 0.175},
        {"model": "Random Forest",      "test_rmse": 2.947, "test_mae": 2.239, "test_r2": 0.365},
        {"model": "XGBoost (default)",  "test_rmse": 2.788, "test_mae": 2.066, "test_r2": 0.432},
        {"model": "XGBoost (tuned)",    "test_rmse": 2.664, "test_mae": 1.983, "test_r2": 0.481},
    ])
    model_path = OUT_DIR / "model_comparison.csv"
    model_df.to_csv(model_path, index=False)
    print(f"  model_comparison.csv — {len(model_df):>6,} rows × {model_df.shape[1]} cols")

    # ------------------------------------------------------------
    # 7. Feature importance (Page 5)
    # ------------------------------------------------------------
    importance_df = pd.DataFrame([
        {"feature": "Temperature",       "importance": 0.125},
        {"feature": "Rural-remote area", "importance": 0.088},
        {"feature": "Iberia region",     "importance": 0.082},
        {"feature": "Year",              "importance": 0.074},
        {"feature": "Urban area",        "importance": 0.069},
        {"feature": "Traffic station",   "importance": 0.062},
        {"feature": "Suburban area",     "importance": 0.062},
        {"feature": "Season (cos)",      "importance": 0.059},
        {"feature": "Season (sin)",      "importance": 0.059},
        {"feature": "Precipitation",     "importance": 0.046},
        {"feature": "Dewpoint",          "importance": 0.044},
        {"feature": "Rural-regional",    "importance": 0.040},
        {"feature": "Pressure",          "importance": 0.037},
        {"feature": "Latitude",          "importance": 0.037},
        {"feature": "Wind speed",        "importance": 0.036},
    ])
    importance_path = OUT_DIR / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    print(f"  feature_importance.csv — {len(importance_df):>6,} rows × {importance_df.shape[1]} cols")

    # ------------------------------------------------------------
    # 8. Dust signature (bonus — for Page 2 annotation)
    # ------------------------------------------------------------
    export("dust_ratio", """
        SELECT
            region,
            month,
            ROUND(AVG(pm10 / NULLIF(pm25, 0)), 2) AS pm10_pm25_ratio,
            COUNT(*)                              AS n_obs
        FROM pm25_monthly
        WHERE pm10 IS NOT NULL AND pm25 IS NOT NULL
        GROUP BY region, month
        ORDER BY region, month
    """)

    print(f"\nAll CSVs saved to: {OUT_DIR}")
    print("\nNext: upload these to Tableau Public.")


if __name__ == "__main__":
    main()