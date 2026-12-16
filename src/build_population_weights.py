# src/build_population_weights.py
# Purpose: Build a per-station population weight for the population-weighted
#          PM2.5 analysis.
# Output:  data/processed/station_population_weights.csv
#
# Method
#   - 20 countries with official NUTS-3: weight = NUTS-3 population
#     (2020; 2019 for the UK, because Eurostat stopped UK reporting after 2019)
#     divided by the number of stations in that NUTS-3 region.
#   - BA and XK have no official NUTS-3 classification; 2 UK stations sit in
#     UKK24 (a post-2019 code absent from the population table) and 1 Spanish
#     station has an offshore coordinate (ES2037A). These 31 stations get a
#     weight from the GHSL 1 km population grid (2020): every 1 km pixel
#     within 25 km of a fallback station is assigned to the nearest fallback
#     station, and the station weight is the sum of its assigned pixels.

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from rasterio.windows import Window, from_bounds

ROOT = Path(__file__).parent.parent
NUTS_GEO = ROOT / "data" / "raw" / "nuts" / "NUTS_RG_03M_2021_4326.geojson"
NUTS_POP = ROOT / "data" / "raw" / "nuts" / "pop_nuts3.tsv"
GHSL_DIR = ROOT / "data" / "raw" / "ghsl"
STATIONS = ROOT / "app_data" / "pm25_monthly_ext.csv"
OUT = ROOT / "data" / "processed" / "station_population_weights.csv"

COUNTRY_MAP = {"GR": "EL", "GB": "UK"}
NUTS_COUNTRIES = ['PT', 'ES', 'FR', 'DE', 'IT', 'PL', 'SE', 'FI', 'NO', 'UK',
                  'RO', 'TR', 'BE', 'NL', 'CZ', 'SK', 'AT', 'EL', 'MK', 'RS']
SNAP_KM = 5.0
RADIUS_KM = 25.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised haversine distance in km. Arrays broadcast against each other."""
    r = 6371.0
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def load_stations():
    st = pd.read_csv(STATIONS, usecols=["station_id", "country", "latitude", "longitude"])
    st = st.drop_duplicates("station_id").reset_index(drop=True)
    st["nuts_country"] = st["country"].replace(COUNTRY_MAP)
    return st


def load_nuts3():
    g = gpd.read_file(NUTS_GEO)
    return g[g["LEVL_CODE"] == 3][["NUTS_ID", "CNTR_CODE", "NAME_LATN", "geometry"]].copy()


def load_population():
    df = pd.read_csv(NUTS_POP, sep="\t", low_memory=False)
    parts = df.iloc[:, 0].str.split(",", expand=True)
    parts.columns = ["freq", "unit", "sex", "age", "geo"]
    df = pd.concat([parts, df.iloc[:, 1:]], axis=1)
    df.columns = ["freq", "unit", "sex", "age", "geo"] + [c.strip() for c in df.columns[5:]]
    tot = df[(df["sex"] == "T") & (df["age"] == "TOTAL")].copy()
    for y in ["2019", "2020"]:
        tot[y] = pd.to_numeric(tot[y].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    pop = tot[["geo", "2020", "2019"]].rename(columns={"geo": "NUTS_ID"})
    pop["pop_weight"] = pop["2020"].fillna(pop["2019"])
    pop["pop_year"] = np.where(pop["2020"].notna(), 2020, 2019)
    return pop[["NUTS_ID", "pop_weight", "pop_year"]]


def assign_nuts(stations, nuts3, pop):
    """Join stations to NUTS-3 polygons, snap coastline points, merge population."""
    st20 = stations[stations["nuts_country"].isin(NUTS_COUNTRIES)].copy()
    pts = gpd.GeoDataFrame(
        st20, geometry=gpd.points_from_xy(st20["longitude"], st20["latitude"]), crs="EPSG:4326"
    )
    j = gpd.sjoin(pts, nuts3, how="left", predicate="intersects").drop_duplicates("station_id")

    matched = j[j["NUTS_ID"].notna()][["station_id", "NUTS_ID", "NAME_LATN", "CNTR_CODE"]].copy()
    unmatched = j[j["NUTS_ID"].isna()].copy()

    snapped = pd.DataFrame(columns=["station_id", "NUTS_ID", "NAME_LATN", "CNTR_CODE"])
    if len(unmatched):
        pts_m = gpd.GeoDataFrame(
            unmatched[["station_id"]], geometry=unmatched["geometry"], crs="EPSG:4326"
        ).to_crs("EPSG:3035")
        nuts_proj = nuts3.to_crs("EPSG:3035")
        near = gpd.sjoin_nearest(pts_m, nuts_proj, how="left", distance_col="dist_m")
        near = near.drop_duplicates("station_id")
        near = near[near["dist_m"] <= SNAP_KM * 1000]
        snapped = near[["station_id", "NUTS_ID", "NAME_LATN", "CNTR_CODE"]].copy()

    res = pd.concat([matched, snapped], ignore_index=True)
    res = res.merge(pop, on="NUTS_ID", how="left")

    ok = res[res["pop_weight"].notna()].copy()
    ok["n_stations"] = ok.groupby("NUTS_ID")["station_id"].transform("count")
    ok["weight"] = ok["pop_weight"] / ok["n_stations"]
    ok["weight_source"] = "NUTS3"
    return ok


def compute_raster_weights(fb):
    """Voronoi assignment of GHSL 1 km pixels within RADIUS_KM to nearest fallback station."""
    lons = fb["longitude"].to_numpy()
    lats = fb["latitude"].to_numpy()
    w = np.zeros(len(fb), dtype=float)

    for tif in sorted(GHSL_DIR.glob("GHS_POP_*.tif")):
        with rasterio.open(tif) as src:
            b = src.bounds
            sel = ((lons > b.left - 0.5) & (lons < b.right + 0.5)
                   & (lats > b.bottom - 0.5) & (lats < b.top + 0.5))
            if not sel.any():
                continue
            sel_idx = np.where(sel)[0]
            slons, slats = lons[sel_idx], lats[sel_idx]

            pad = 0.35
            win = from_bounds(slons.min() - pad, slats.min() - pad,
                              slons.max() + pad, slats.max() + pad, src.transform)
            win = win.intersection(Window(0, 0, src.width, src.height))
            data = src.read(1, window=win).astype("float64")
            rows, cols = np.indices(data.shape)
            xs, ys = xy(src.transform, win.row_off + rows, win.col_off + cols, offset="center")
            xs = np.asarray(xs).ravel()
            ys = np.asarray(ys).ravel()
            vals = data.ravel()

            d = haversine_km(ys[:, None], xs[:, None], slats[None, :], slons[None, :])
            mind = d.min(axis=1)
            nearest = d.argmin(axis=1)
            inside = mind <= RADIUS_KM
            for k, st_idx in enumerate(sel_idx):
                m = inside & (nearest == k)
                if m.any():
                    w[st_idx] += vals[m].sum()

    return w


def main():
    print("Loading stations, NUTS-3 polygons, population...")
    stations = load_stations()
    nuts3 = load_nuts3()
    pop = load_population()
    print(f"  stations: {len(stations)} | NUTS-3 polygons: {len(nuts3)}")

    ok = assign_nuts(stations, nuts3, pop)
    print(f"  NUTS-3 weighted stations: {len(ok)}")

    fallback_ids = set(stations["station_id"]) - set(ok["station_id"])
    fb = stations[stations["station_id"].isin(fallback_ids)].copy()
    print(f"  raster fallback stations: {len(fb)} "
          f"(BA={sum(fb.country=='BA')}, XK={sum(fb.country=='XK')}, "
          f"GB={sum(fb.country=='GB')}, ES={sum(fb.country=='ES')})")

    print("Computing raster weights (Voronoi, 25 km radius)...")
    fb_weights = compute_raster_weights(fb)
    fb_out = fb[["station_id", "country", "latitude", "longitude"]].copy()
    fb_out["weight"] = fb_weights
    fb_out["weight_source"] = "GHSL_1km"
    fb_out["NUTS_ID"] = np.nan
    fb_out["pop_year"] = 2020
    fb_out["n_stations"] = np.nan

    nuts_out = stations.merge(
        ok[["station_id", "weight", "weight_source", "NUTS_ID", "pop_year", "n_stations"]],
        on="station_id", how="inner",
    )

    out = pd.concat([
        nuts_out[["station_id", "country", "latitude", "longitude",
                  "weight", "weight_source", "NUTS_ID", "pop_year", "n_stations"]],
        fb_out[["station_id", "country", "latitude", "longitude",
                "weight", "weight_source", "NUTS_ID", "pop_year", "n_stations"]],
    ], ignore_index=True).sort_values("station_id").reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nWrote {len(out)} rows -> {OUT}")

    print("\nBy weight_source:")
    print(out["weight_source"].value_counts().to_string())
    print("\nWeight describe:")
    print(out["weight"].describe().round(0).to_string())
    print("\nSmallest 5 weights:")
    print(out.nsmallest(5, "weight")[["station_id", "country", "weight", "weight_source"]].to_string(index=False))
    print("\nLargest 5 weights:")
    print(out.nlargest(5, "weight")[["station_id", "country", "weight", "weight_source"]].to_string(index=False))


if __name__ == "__main__":
    main()