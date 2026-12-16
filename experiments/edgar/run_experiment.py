# experiments/edgar/run_experiment.py
# Purpose: Experiment 8 — add EDGAR gridded PM2.5 emissions as a feature.
# Same features, split, and hyperparameters as the production model; only
# difference is the added EDGAR column. 2023 has no EDGAR (v8.1 ends at 2022)
# so 2022 values are carried forward per station.

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).parent.parent.parent
DATA = ROOT / "app_data" / "pm25_with_weather_ext.csv"
EDGAR = ROOT / "data" / "processed" / "station_edgar_pm25.csv"
OUT = Path(__file__).parent / "results.csv"

XGB_PARAMS = dict(
    colsample_bytree=0.908897907718663,
    learning_rate=0.04974313630683449,
    max_depth=9,
    min_child_weight=3,
    n_estimators=180,
    random_state=42,
    subsample=0.88453678109946,
    n_jobs=-1,
)

NUM_COLS = ["year", "month_sin", "month_cos", "latitude", "longitude",
            "temp_mean", "dewpoint_mean", "wind_mean", "pressure_mean",
            "precip_sum", "blh_mean"]
CAT_COLS = ["region", "station_type", "station_area"]


def make_pipeline(num_cols):
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    return Pipeline([("preprocessor", pre),
                     ("model", XGBRegressor(**XGB_PARAMS))])


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    rmse = float(np.sqrt(np.mean((y_test - pred) ** 2)))
    mae = float(np.mean(np.abs(y_test - pred)))
    r2 = float(1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2))
    ex = y_test >= 30
    ex_bias = float(np.mean(pred[ex] - y_test[ex])) if ex.any() else float("nan")
    ex_rmse = float(np.sqrt(np.mean((y_test[ex] - pred[ex]) ** 2))) if ex.any() else float("nan")
    print(f"{name:<26} RMSE {rmse:.3f}  MAE {mae:.3f}  R² {r2:.3f}  | "
          f"extreme n={int(ex.sum())} RMSE {ex_rmse:.2f} bias {ex_bias:+.2f}")
    return dict(name=name, rmse=rmse, mae=mae, r2=r2,
                extreme_n=int(ex.sum()), extreme_rmse=ex_rmse, extreme_bias=ex_bias)


def region_importance(model, num_cols, label):
    names = model.named_steps["preprocessor"].get_feature_names_out()
    imp = model.named_steps["model"].feature_importances_
    s = pd.Series(imp, index=names).sort_values(ascending=False)
    reg = s[s.index.str.startswith("cat__region_")].sum()
    print(f"\n{label} — region total importance: {reg:.3f}")
    print(s.head(12).round(3).to_string())
    return s


def main():
    df = pd.read_csv(DATA)
    print(f"data: {len(df):,} rows × {df.shape[1]} cols")
    assert {"station_id", "year", "month", "pm25", "temp_mean", "blh_mean"}.issubset(df.columns)

    # --- attach EDGAR, carry 2022 forward to 2023 ---
    e = pd.read_csv(EDGAR)
    df = df.merge(e, on=["station_id", "year"], how="left")
    last = (e[e["year"] == 2022][["station_id", "edgar_pm25_t"]]
            .rename(columns={"edgar_pm25_t": "edgar_2022"}))
    df = df.merge(last, on="station_id", how="left")
    df["edgar_pm25_t"] = df["edgar_pm25_t"].fillna(df["edgar_2022"])
    df = df.drop(columns=["edgar_2022"])
    print(f"missing EDGAR after 2022 carry-forward: {df['edgar_pm25_t'].isna().sum()}")
    df["edgar_log"] = np.log1p(df["edgar_pm25_t"])

    # --- month features (same as production) ---
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    train = df[df["year"] <= 2021]
    test = df[df["year"] >= 2022]
    print(f"train {len(train):,} | test {len(test):,}\n")

    y_train, y_test = train["pm25"], test["pm25"]
    results = []

    # 1. Production baseline (no EDGAR) — sanity check vs R² = 0.710
    p = make_pipeline(NUM_COLS)
    p.fit(train[NUM_COLS + CAT_COLS], y_train)
    results.append(evaluate("baseline (no EDGAR)", p, test[NUM_COLS + CAT_COLS], y_test))
    region_importance(p, NUM_COLS, "baseline")

    # 2. + EDGAR raw
    num2 = NUM_COLS + ["edgar_pm25_t"]
    p2 = make_pipeline(num2)
    p2.fit(train[num2 + CAT_COLS], y_train)
    results.append(evaluate("+ EDGAR raw (t/cell)", p2, test[num2 + CAT_COLS], y_test))
    s2 = region_importance(p2, num2, "+ EDGAR raw")

    # 3. + EDGAR log1p
    num3 = NUM_COLS + ["edgar_log"]
    p3 = make_pipeline(num3)
    p3.fit(train[num3 + CAT_COLS], y_train)
    results.append(evaluate("+ EDGAR log1p", p3, test[num3 + CAT_COLS], y_test))

    pd.DataFrame(results).to_csv(OUT, index=False)
    print(f"\nWrote -> {OUT}")

    # EDGAR's own importance in model 2
    print(f"\nEDGAR raw importance: {s2.get('num__edgar_pm25_t', 0):.3f}")


if __name__ == "__main__":
    main()