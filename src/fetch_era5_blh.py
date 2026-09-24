# src/fetch_era5_blh.py
# Purpose: Fetch ERA5 monthly boundary layer height (blh) for the same
#          region as the main ERA5 fetch.
# Output: data/raw/era5_blh.nc
#
# Boundary layer height is a first-order driver of pollution accumulation:
# when the boundary layer collapses (typically at night or in winter
# high-pressure systems), pollutants concentrate near the surface.
#
# This is a SEPARATE fetch from the main ERA5 data so it can be tested
# independently without modifying the production pipeline.

from pathlib import Path

import cdsapi

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Same bounding box as the main ERA5 fetch
AREA = [72, -10, 35, 32]

VARIABLES = ["boundary_layer_height"]

YEARS = [str(y) for y in range(2015, 2024)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]


if __name__ == "__main__":
    out_file = DATA_DIR / "era5_blh.nc"

    if out_file.exists():
        print(f"File already exists: {out_file}")
        print("Delete it to re-download.")
        raise SystemExit(0)

    print("Requesting ERA5 boundary layer height from Copernicus CDS...")
    print(f"  Area:      {AREA}  (N, W, S, E)")
    print(f"  Variable:  boundary_layer_height")
    print(f"  Years:     {YEARS[0]}–{YEARS[-1]}")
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