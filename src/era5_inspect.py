# src/era5_inspect.py
# Purpose: Inspect the ERA5 NetCDF files (CDS format).

from pathlib import Path
import xarray as xr

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"

for filename in ["era5_avg.nc", "era5_accum.nc"]:
    path = DATA_DIR / filename
    print("\n" + "=" * 70)
    print(f"FILE: {filename}")
    print("=" * 70)

    ds = xr.open_dataset(path, engine="netcdf4")

    print("\nDimensions:")
    for dim, size in ds.sizes.items():
        print(f"  {dim:15s} = {size}")

    print("\nVariables:")
    for name, var in ds.data_vars.items():
        units = var.attrs.get("units", "N/A")
        long_name = var.attrs.get("long_name", "")
        print(f"  {name:15s}  dims={var.dims}  units={units}  — {long_name}")

    print("\nCoordinates:")
    if "latitude" in ds.coords:
        print(f"  latitude:  {float(ds.latitude.min()):.2f} to {float(ds.latitude.max()):.2f} "
              f"({len(ds.latitude)} points)")
    if "longitude" in ds.coords:
        print(f"  longitude: {float(ds.longitude.min()):.2f} to {float(ds.longitude.max()):.2f} "
              f"({len(ds.longitude)} points)")

    # Handle both old ("time") and new ("valid_time") conventions
    time_coord = None
    for candidate in ["valid_time", "time"]:
        if candidate in ds.coords:
            time_coord = candidate
            break

    if time_coord:
        times = ds[time_coord].values
        print(f"  {time_coord}: {len(times)} steps from {times[0]} to {times[-1]}")
    else:
        print("  (no time coordinate found)")

    ds.close()