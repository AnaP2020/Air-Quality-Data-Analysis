# experiments/edgar/build_edgar_features.py
# Purpose: Sample EDGAR v8.1 annual PM2.5 grids at station coordinates.
# Input:   data/raw/edgar/v8.1_FT2022_AP_PM2.5_{2015..2022}_TOTALS_emi.nc
# Output:  data/processed/station_edgar_pm25.csv  (one row per station-year)
#
# EDGAR v8.1 ends at 2022. 2023 is handled at model time by carrying each
# station's 2022 value forward (see run_experiment.py).

from pathlib import Path

import pandas as pd
import xarray as xr

ROOT = Path(__file__).parent.parent.parent
COORDS = ROOT / "app_data" / "pm25_monthly_ext.csv"
EDGAR_DIR = ROOT / "data" / "raw" / "edgar"
OUT = ROOT / "data" / "processed" / "station_edgar_pm25.csv"

YEARS = range(2015, 2023)


def main():
    coords = (
        pd.read_csv(COORDS, usecols=["station_id", "latitude", "longitude"])
        .drop_duplicates("station_id")
    )
    print(f"stations: {len(coords):,}")

    rows = []
    for y in YEARS:
        path = EDGAR_DIR / f"v8.1_FT2022_AP_PM2.5_{y}_TOTALS_emi.nc"
        if not path.exists():
            raise FileNotFoundError(f"missing EDGAR grid: {path}")
        ds = xr.open_dataset(path)
        vals = [
            float(ds["emissions"].sel(lat=r["latitude"], lon=r["longitude"], method="nearest"))
            for _, r in coords.iterrows()
        ]
        ds.close()
        df_y = coords[["station_id"]].copy()
        df_y["year"] = y
        df_y["edgar_pm25_t"] = vals
        rows.append(df_y)
        print(f"  {y}: median {sorted(vals)[len(vals) // 2]:.1f}  max {max(vals):.1f}")

    out = pd.concat(rows, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nWrote {len(out):,} rows ({out['station_id'].nunique():,} stations × {out['year'].nunique()} years) -> {OUT}")


if __name__ == "__main__":
    main()