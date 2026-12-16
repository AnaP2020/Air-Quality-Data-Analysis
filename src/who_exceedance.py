# src/who_exceedance.py
# Purpose: Population-weighted exposure above the WHO annual PM2.5 guideline (5 µg/m³).
# Output:  app_data/who_exceedance.csv (overall + per-region)

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
MONTHLY = ROOT / "app_data" / "pm25_monthly_ext.csv"
WEIGHTS = ROOT / "data" / "processed" / "station_population_weights.csv"
OUT = ROOT / "app_data" / "who_exceedance.csv"

WHO_GUIDELINE = 5.0


def main():
    m = pd.read_csv(MONTHLY, usecols=["station_id", "region", "pm25"])
    w = pd.read_csv(WEIGHTS, usecols=["station_id", "weight"])

    st = (
        m.groupby(["station_id", "region"])["pm25"]
        .mean()
        .reset_index()
        .merge(w, on="station_id", how="left")
    )
    assert st["weight"].notna().all(), "station missing population weight"

    W = st["weight"].sum()
    above = st[st["pm25"] > WHO_GUIDELINE]
    w_above = above["weight"].sum() / W
    w_mean = (st["pm25"] * st["weight"]).sum() / W

    print(f"stations: {len(st):,} | above {WHO_GUIDELINE} µg/m³: {len(above):,} ({len(above)/len(st)*100:.1f}%)")
    print(f"population-weighted share above guideline: {w_above*100:.1f}%")
    print(f"population-weighted mean: {w_mean:.2f} µg/m³ | exceedance: {w_mean - WHO_GUIDELINE:.2f}")

    rows = []
    for g, sub in st.groupby("region"):
        Wg = sub["weight"].sum()
        above_g = sub[sub["pm25"] > WHO_GUIDELINE]["weight"].sum() / Wg
        mean_g = (sub["pm25"] * sub["weight"]).sum() / Wg
        rows.append({
            "region": g,
            "pop_above_guideline_pct": round(above_g * 100, 1),
            "weighted_mean": round(mean_g, 2),
            "exceedance": round(mean_g - WHO_GUIDELINE, 2),
        })

    reg = pd.DataFrame(rows).sort_values("weighted_mean", ascending=False)
    print()
    print(reg.to_string(index=False))

    overall = pd.DataFrame([{
        "region": "ALL",
        "pop_above_guideline_pct": round(w_above * 100, 1),
        "weighted_mean": round(w_mean, 2),
        "exceedance": round(w_mean - WHO_GUIDELINE, 2),
    }])

    out = pd.concat([overall, reg], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nWrote {len(out)} rows -> {OUT}")


if __name__ == "__main__":
    main()