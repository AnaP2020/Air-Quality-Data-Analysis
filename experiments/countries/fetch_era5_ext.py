# experiments/countries/fetch_era5_ext.py
# Purpose: Fetch extended ERA5 main variables (temp, dewpoint, wind,
#          pressure, precipitation) for the 12-country area.

from pathlib import Path
import cdsapi

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

AREA = [72, -10, 35, 46]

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
    out_file = DATA_DIR / "era5_ext_monthly.nc"

    if out_file.exists():
        print(f"Already exists: {out_file}")
        raise SystemExit(0)

    print(f"Fetching extended ERA5 main variables (area={AREA})...")
    print("This may take 10–30 minutes.")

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

    print(f"\n✓ Saved: {out_file}")
    print(f"  Size: {out_file.stat().st_size / 1024 / 1024:.1f} MB")