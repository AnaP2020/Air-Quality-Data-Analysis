# src/check_weather_coverage.py
# Purpose: Check the distance from each PM2.5 station to its nearest
#          weather station. Used to validate that 60 weather stations
#          are enough for nearest-neighbor matching.

from pathlib import Path

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.db import get_engine

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"


def main() -> None:
    engine = get_engine()

    # All PM2.5 stations (the full 192)
    pm = pd.read_sql("""
        SELECT DISTINCT station_id, latitude, longitude
        FROM pm25_analysis
    """, engine)

    # Weather stations (the 60 already fetched)
    weather_ids = pd.read_csv(DATA_DIR / "weather_monthly.csv", usecols=["station_id"])
    weather_id_list = tuple(weather_ids["station_id"].unique())

    # Coordinates of weather stations
    wx = pd.read_sql(f"""
        SELECT DISTINCT station_id, latitude, longitude
        FROM pm25_analysis
        WHERE station_id IN {weather_id_list}
    """, engine)

    print(f"PM2.5 stations:   {len(pm)}")
    print(f"Weather stations: {len(wx)}")

    # Nearest neighbor in (lat, lon) space
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(wx[["latitude", "longitude"]])
    distances, _ = nn.kneighbors(pm[["latitude", "longitude"]])

    # Convert degrees → km. 1° latitude ≈ 111 km.
    # For a rough estimate, use 111 for both (adequate for this check).
    pm["dist_km"] = distances.flatten() * 111

    print("\nDistance to nearest weather station (km):")
    print(pm["dist_km"].describe().round(2).to_string())

    print("\nCoverage summary:")
    print(f"  Within 30 km:   {(pm['dist_km'] < 30).sum():3d}/{len(pm)}")
    print(f"  Within 50 km:   {(pm['dist_km'] < 50).sum():3d}/{len(pm)}")
    print(f"  Within 100 km:  {(pm['dist_km'] < 100).sum():3d}/{len(pm)}")
    print(f"  Over 100 km:    {(pm['dist_km'] >= 100).sum():3d}/{len(pm)}")

    # Save per-station distances for later inspection
    out_path = DATA_DIR / "station_weather_distance.csv"
    pm.sort_values("dist_km", ascending=False).to_csv(out_path, index=False)
    print(f"\nSaved per-station distances to: {out_path}")


if __name__ == "__main__":
    main()