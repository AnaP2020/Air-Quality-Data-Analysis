# Models

Trained model artifacts for the PM2.5 prediction task.

## Files (not tracked in git)

| File | Description |
|------|-------------|
| `xgb_pm25_with_weather.joblib` | Production model — tuned XGBoost pipeline (preprocessing + model) including ERA5 weather and boundary layer height |

## How to Regenerate

Run `notebooks/03_modeling_pm25.ipynb` end-to-end. The final cell saves the model to this directory.

Regenerating requires the MySQL database and the combined view
`pm25_with_weather_ext` to be built. See the main README's
"How to Reproduce" section for the full pipeline.

## Model Summary

**Production model** (`xgb_pm25_with_weather.joblib`):

- **Algorithm:** XGBoost Regressor (tuned via RandomizedSearchCV)
- **Features (14):** year, month_sin, month_cos, latitude, longitude,
  temp_mean, dewpoint_mean, wind_mean, pressure_mean, precip_sum,
  **blh_mean**, region, station_type, station_area
- **Target:** monthly PM2.5 (µg/m³)
- **Training set:** 2015–2021 (58,410 rows)
- **Test set:** 2022–2023 (24,344 rows)
- **Test R²:** 0.710
- **Test RMSE:** 3.691 µg/m³
- **Test MAE:** 2.331 µg/m³
- **Extreme-value bias (PM2.5 ≥ 30):** −5.34 µg/m³

## Progression

The production model is the result of a series of improvements documented in
`experiments/README.md`:

| Configuration | Test R² |
|---------------|---------|
| 2 regions, no weather | 0.210 |
| 2 regions, with weather | 0.481 |
| 5 regions (8 countries), with weather | 0.596 |
| 5 regions, with weather + BLH | 0.632 |
| 8 regions (22 countries), with weather + BLH | **0.710** |

**Note on RMSE:** RMSE rose from 2.664 (2-region model) to 3.691 (production)
even as R² rose from 0.481 to 0.710. This is expected — the production model
sees the Western Balkans, where PM2.5 reaches 150+ µg/m³. Higher variance in
the test set produces higher absolute error, but the model explains more of
it. R² and RMSE must be read together.

## Region as a Feature

The production model uses `region` as a categorical feature. A reviewer
concern — that this makes the model "descriptive, not predictive" — was
tested and refuted:

| Variant | Test R² | Δ |
|---------|---------|---|
| Production (with region) | 0.7098 | — |
| No region (coordinates kept) | 0.7072 | −0.003 |
| No region, no coordinates | 0.3848 | −0.325 |

Removing `region` while keeping coordinates changes performance by 0.003 —
noise. The model learns continuous geographic structure, not regional
averages. Full write-up in `experiments/no_region/`.

## Extreme-Value Behaviour

The model underestimates extreme events (PM2.5 ≥ 30 µg/m³) by ~5.3 µg/m³
on average. This is a **data scarcity limitation, not a modeling failure** —
only 438 of 24,344 test samples fall in the extreme range. Three remedies
were tested and rejected (see Experiments 6 and 7 in `experiments/README.md`).

## Seasonal Behaviour

Model performance varies by season. Summer has the lowest R² (0.500) but
also the lowest RMSE (2.23 µg/m³) — the low R² reflects low variance, not
poor prediction. Full breakdown in `notebooks/06_seasonal_analysis.ipynb`.