# src/fetch_era5.py
# Purpose: Fetch ERA5 monthly weather data for the mainland European region
#          covering all PM2.5 stations.
# Output: data/raw/era5_monthly_2015_2023.nc (NetCDF)
#
# Notes:
# - Requests a bounding box around mainland Europe (35–60°N, -10–30°E).
# - Downloads gridded data (0.25° x 0.25°), NOT per-station.
#   Interpolation to station coordinates happens in a separate step.
# - CDS processes requests asynchronously; may take 5–20 minutes.

from pathlib import Path

import cdsapi

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Bounding box: [North, West, South, East]
AREA = [72, -10, 35, 32]

# Variables (ERA5 names)
VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation",
    "surface_pressure",
]

YEARS = [str(y) for y in range(2015, 2024)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]


if __name__ == "__main__":
    out_file = DATA_DIR / "era5_monthly_2015_2023.nc"

    if out_file.exists():
        print(f"File already exists: {out_file}")
        print("Delete it to re-download, or continue to the interpolation step.")
        raise SystemExit(0)

    print("Requesting ERA5 monthly data from Copernicus CDS...")
    print(f"  Area:      {AREA}  (N, W, S, E)")
    print(f"  Variables: {len(VARIABLES)}")
    print(f"  Years:     {YEARS[0]}–{YEARS[-1]}")
    print(f"  Months:    01–12")
    print(f"  Output:    {out_file}")
    print("\nThis may take 5–20 minutes (CDS queue). Please wait...\n")

    c = cdsapi.Client()

    c.retrieve(
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": VARIABLES,
            "year": YEARS,
            "month": MONTHS,
            "time": "00:00",
            "area": AREA,
            "grid": [0.25, 0.25],
            "format": "netcdf",
        },
        str(out_file),
    )

    size_mb = out_file.stat().st_size / 1024 / 1024
    print(f"\n✓ Saved: {out_file}")
    print(f"  Size: {size_mb:.1f} MB")