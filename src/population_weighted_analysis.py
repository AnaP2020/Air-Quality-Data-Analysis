# src/population_weighted_analysis.py
# Purpose: Compare station-weighted vs population-weighted regional PM2.5.
# Output:  app_data/region_population_weighted.csv

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
MONTHLY = ROOT / "app_data" / "pm25_monthly_ext.csv"
WEIGHTS = ROOT / "data" / "processed" / "station_population_weights.csv"
OUT = ROOT / "app_data" / "region_population_weighted.csv"


def main():
    m = pd.read_csv(MONTHLY, usecols=["station_id", "region", "pm25"])
    w = pd.read_csv(WEIGHTS, usecols=["station_id", "weight"])

    d = m.merge(w, on="station_id", how="inner")
    assert d["station_id"].nunique() == m["station_id"].nunique(), "station with no weight"

    sw = d.groupby("region")["pm25"].mean()
    pw = d.groupby("region").apply(
        lambda g: (g["pm25"] * g["weight"]).sum() / g["weight"].sum(),
        include_groups=False,
    )

    out = pd.DataFrame({
        "station_weighted": sw.round(2),
        "population_weighted": pw.round(2),
    })
    out["diff"] = (out["population_weighted"] - out["station_weighted"]).round(2)
    out["pct_change"] = ((out["diff"] / out["station_weighted"]) * 100).round(1)
    out["station_rank"] = out["station_weighted"].rank(ascending=False).astype(int)
    out["population_rank"] = out["population_weighted"].rank(ascending=False).astype(int)
    out = out.sort_values("station_weighted", ascending=False).reset_index()

    out.to_csv(OUT, index=False)
    print(f"Wrote {len(out)} regions -> {OUT}\n")
    print(out.to_string(index=False))

    ratio_sw = out["station_weighted"].max() / out["station_weighted"].min()
    ratio_pw = out["population_weighted"].max() / out["population_weighted"].min()
    print(f"\nMax/min ratio: station-weighted {ratio_sw:.2f}x | population-weighted {ratio_pw:.2f}x")


if __name__ == "__main__":
    main()