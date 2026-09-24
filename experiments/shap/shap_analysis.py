# experiments/shap/shap_analysis.py
# Purpose: Compute SHAP values for the extended XGBoost model to explain
#          which features drive predictions and how.
#
# Output:
#   experiments/shap/shap_summary.png
#   experiments/shap/shap_bar.png
#   experiments/shap/shap_dependence_temp.png
#   experiments/shap/shap_dependence_blh.png
#   experiments/shap/feature_importance.csv
#
# Run from project root: python -m experiments.shap.shap_analysis

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBRegressor

from src.db import get_engine

OUT_DIR = Path(__file__).parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Fixed hyperparameters — same as the per-region experiment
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

numeric_features = [
    "year", "month_sin", "month_cos", "latitude", "longitude",
    "temp_mean", "dewpoint_mean", "wind_mean", "pressure_mean", "precip_sum",
    "blh_mean",
]
categorical_features = ["region", "station_type", "station_area"]


def main() -> None:
    # -----------------------------------------------------------
    # Load data
    # -----------------------------------------------------------
    print("Loading data...")
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql("SELECT * FROM pm25_with_weather_ext", conn)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    train = df[df["year"] <= 2021]
    test  = df[df["year"] >= 2022]

    X_train = train[numeric_features + categorical_features]
    y_train = train["pm25"]
    X_test  = test[numeric_features + categorical_features]

    # -----------------------------------------------------------
    # Train model
    # -----------------------------------------------------------
    print("Training XGBoost model...")
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(**XGB_PARAMS)),
    ])
    pipeline.fit(X_train, y_train)

    # -----------------------------------------------------------
    # Extract transformed features for SHAP
    # -----------------------------------------------------------
    print("Transforming features...")
    X_train_t = pipeline.named_steps["preprocessor"].transform(X_train)
    X_test_t  = pipeline.named_steps["preprocessor"].transform(X_test)

    ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    ohe_features = list(ohe.get_feature_names_out(categorical_features))
    all_features = numeric_features + ohe_features

    # Convert to DataFrame so SHAP labels are readable
    X_train_df = pd.DataFrame(X_train_t, columns=all_features)
    X_test_df  = pd.DataFrame(X_test_t,  columns=all_features)

    # -----------------------------------------------------------
    # Compute SHAP values
    # -----------------------------------------------------------
    print("Computing SHAP values (may take 1–2 minutes)...")
    model = pipeline.named_steps["model"]
    explainer = shap.TreeExplainer(model)

    # Sample 3000 rows for speed
    sample = X_test_df.sample(min(3000, len(X_test_df)), random_state=42)
    shap_values = explainer.shap_values(sample)

    # -----------------------------------------------------------
    # Global summary plot — beeswarm
    # -----------------------------------------------------------
    print("Generating summary plot...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # -----------------------------------------------------------
    # Bar plot — mean |SHAP| per feature
    # -----------------------------------------------------------
    print("Generating bar plot...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, sample, plot_type="bar", show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # -----------------------------------------------------------
    # Dependence plots for key features
    # -----------------------------------------------------------
    for feature in ["temp_mean", "blh_mean"]:
        if feature not in all_features:
            continue
        print(f"Generating dependence plot for {feature}...")
        plt.figure(figsize=(9, 5))
        shap.dependence_plot(feature, shap_values, sample, show=False)
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"shap_dependence_{feature}.png", dpi=150, bbox_inches="tight")
        plt.close()

    # -----------------------------------------------------------
    # Save mean |SHAP| values
    # -----------------------------------------------------------
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": all_features,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    importance_df.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    print("\n" + "=" * 70)
    print("TOP 15 FEATURES BY MEAN |SHAP|")
    print("=" * 70)
    print(importance_df.head(15).round(4).to_string(index=False))

    print(f"\nAll outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()