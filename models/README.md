# Models

Trained model artifacts for the PM2.5 prediction task.

## Files (not tracked in git)

| File | Description |
|------|-------------|
| `xgb_pm25_with_weather.joblib` | Tuned XGBoost pipeline (preprocessing + model), including ERA5 weather features |

## How to Regenerate

Run `notebooks/03_modeling_pm25.ipynb` end-to-end. The final cell saves the model to this directory.

## Model Summary

- **Algorithm:** XGBoost Regressor (tuned via RandomizedSearchCV)
- **Features:** year, month (cyclical), latitude, longitude, region, station type,
  station area, plus ERA5 weather (temperature, dewpoint, wind, surface pressure,
  monthly precipitation)
- **Target:** monthly PM2.5 (µg/m³)
- **Test RMSE:** 2.664 µg/m³
- **Test R²:** 0.481
- **Baseline (without weather):** R² = 0.210