# experiments/per_region/per_region_models.py
# Purpose: Train a separate XGBoost model per European region.
#          Compare R² and feature importance across regions.
#
# Fixed hyperparameters (same for all regions) to isolate signal differences.
# Region feature is dropped (constant within each region).
#
# Run from project root: python -m experiments.per_region.per_region_models

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBRegressor

from src.db import get_engine

OUT_DIR = Path(__file__).parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------
# Fixed hyperparameters for all regional models
# ---------------------------------------------------------------
XGB_PARAMS = {
    "n_estimators":      300,
    "max_depth":         6,
    "learning_rate":     0.05,
    "min_child_weight":  3,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "random_state":      42,
    "n_jobs":            -1,
    "verbosity":         0,
}

# ---------------------------------------------------------------
# Features (identical to global model, minus 'region')
# ---------------------------------------------------------------
numeric_features = [
    "year", "month_sin", "month_cos", "latitude", "longitude",
    "temp_mean", "dewpoint_mean", "wind_mean", "pressure_mean", "precip_sum",
    "blh_mean",
]
categorical_features = ["station_type", "station_area"]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
    )


def main() -> None:
    # -----------------------------------------------------------
    # Load data
    # -----------------------------------------------------------
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql("SELECT * FROM pm25_with_weather_ext", conn)

    print(f"Loaded {len(df):,} rows")
    print(f"Regions: {sorted(df['region'].unique())}\n")

    # Add cyclical month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # -----------------------------------------------------------
    # Loop over regions
    # -----------------------------------------------------------
    results = []
    all_importances = []

    for region in sorted(df["region"].unique()):
        region_df = df[df["region"] == region].copy()

        train = region_df[region_df["year"] <= 2021]
        test  = region_df[region_df["year"] >= 2022]

        if len(train) < 100 or len(test) < 20:
            print(f"Skipping {region}: too few samples "
                  f"(train={len(train)}, test={len(test)})")
            continue

        X_train = train[numeric_features + categorical_features]
        y_train = train["pm25"]
        X_test  = test[numeric_features + categorical_features]
        y_test  = test["pm25"]

        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", XGBRegressor(**XGB_PARAMS)),
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        r2   = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)

        results.append({
            "region":  region,
            "n_train": len(train),
            "n_test":  len(test),
            "test_r2":   round(r2, 4),
            "test_rmse": round(rmse, 3),
            "test_mae":  round(mae, 3),
        })

        # Feature importance
        fitted_model = pipeline.named_steps["model"]
        ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
        ohe_features = list(ohe.get_feature_names_out(categorical_features))
        all_features = numeric_features + ohe_features

        for feat, imp in zip(all_features, fitted_model.feature_importances_):
            all_importances.append({
                "region":    region,
                "feature":   feat,
                "importance": float(imp),
            })

        print(f"Trained {region}: R² = {r2:.4f}, RMSE = {rmse:.3f}")

    # -----------------------------------------------------------
    # Save results
    # -----------------------------------------------------------
    results_df = pd.DataFrame(results).sort_values("test_r2", ascending=False)
    results_df.to_csv(OUT_DIR / "results.csv", index=False)

    importance_df = pd.DataFrame(all_importances)
    importance_df.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    # -----------------------------------------------------------
    # Print summary
    # -----------------------------------------------------------
    print("\n" + "=" * 70)
    print("PER-REGION MODEL PERFORMANCE")
    print("=" * 70)
    print(results_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE BY REGION")
    print("=" * 70)
    pivot = importance_df.pivot(index="feature", columns="region", values="importance")
    print(pivot.round(4).to_string())

    print("\n" + "=" * 70)
    print("TOP 3 FEATURES PER REGION")
    print("=" * 70)
    for region in pivot.columns:
        print(f"\n{region}:")
        top3 = pivot[region].nlargest(3)
        for feat, imp in top3.items():
            print(f"  {feat:35s}  {imp:.4f}")

    print(f"\nResults saved to {OUT_DIR}")


if __name__ == "__main__":
    main()