# src/inequality_analysis.py
# Purpose: Gini, Theil, and Theil decomposition of station-level PM2.5
#          inequality across 1,456 European stations (population-weighted).
# Output:  app_data/region_inequality.csv

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
MONTHLY = ROOT / "app_data" / "pm25_monthly_ext.csv"
WEIGHTS = ROOT / "data" / "processed" / "station_population_weights.csv"
OUT = ROOT / "app_data" / "region_inequality.csv"


def gini(x, w):
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    W = w.sum()
    mu = (w * x).sum() / W
    d = np.abs(x[:, None] - x[None, :])
    return (w[:, None] * w[None, :] * d).sum() / (2 * W * W * mu)


def theil(x, w):
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    W = w.sum()
    mu = (w * x).sum() / W
    r = x / mu
    return (w / W * r * np.log(r)).sum()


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

    x = st["pm25"].values
    wt = st["weight"].values

    # --- overall inequality ---
    g_unw = gini(x, np.ones_like(x))
    t_unw = theil(x, np.ones_like(x))
    g_w = gini(x, wt)
    t_w = theil(x, wt)

    # --- Theil decomposition (Theil T) ---
    W = wt.sum()
    mu = (wt * x).sum() / W
    T = theil(x, wt)

    Tb = 0.0
    Tw = 0.0
    per_region = []
    for g, sub in st.groupby("region"):
        xg = sub["pm25"].values
        wg = sub["weight"].values
        Wg = wg.sum()
        mug = (wg * xg).sum() / Wg
        sg = (Wg / W) * (mug / mu)
        Tb += sg * np.log(mug / mu)
        Tw += sg * theil(xg, wg)
        per_region.append({
            "region": g,
            "mean_pm25": round(float(mug), 2),
            "gini_weighted": round(gini(xg, wg), 3),
            "theil_weighted": round(theil(xg, wg), 3),
            "pop_share": round(float(Wg / W), 3),
        })

    assert abs(Tb + Tw - T) < 1e-9, f"decomposition off: {Tb + Tw:.6f} vs {T:.6f}"

    print(f"stations: {len(st):,}")
    print(f"unweighted  Gini {g_unw:.3f}  Theil {t_unw:.3f}")
    print(f"weighted    Gini {g_w:.3f}  Theil {t_w:.3f}")
    print(f"decomposition: total {T:.4f} = between {Tb:.4f} ({Tb/T*100:.1f}%) + within {Tw:.4f} ({Tw/T*100:.1f}%)")

    summary = pd.DataFrame([
        {"metric": "gini_unweighted", "value": round(float(g_unw), 4)},
        {"metric": "theil_unweighted", "value": round(float(t_unw), 4)},
        {"metric": "gini_weighted", "value": round(float(g_w), 4)},
        {"metric": "theil_weighted", "value": round(float(t_w), 4)},
        {"metric": "theil_between", "value": round(float(Tb), 4)},
        {"metric": "theil_within", "value": round(float(Tw), 4)},
        {"metric": "between_share_pct", "value": round(float(Tb / T * 100), 1)},
        {"metric": "within_share_pct", "value": round(float(Tw / T * 100), 1)},
    ])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT, index=False)
    print(f"\nWrote summary -> {OUT}")

    reg = pd.DataFrame(per_region).sort_values("gini_weighted", ascending=False)
    reg.to_csv(OUT.with_name("region_inequality_by_region.csv"), index=False)
    print("Wrote per-region ->", OUT.with_name("region_inequality_by_region.csv"))
    print(reg.to_string(index=False))


if __name__ == "__main__":
    main()