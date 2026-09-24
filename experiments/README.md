# Experiments Log

This folder documents the modeling experiments explored during the project.
Each experiment tests one hypothesis about how to improve the PM2.5 model.

**Baseline:** `notebooks/03_modeling_pm25.ipynb` (R² = 0.596, 5 regions, 8 countries)
**Final model:** To be determined at the end of the experiment phase.

---

## Summary Table

| # | Experiment | Status | Test R² | Extreme Bias | Verdict |
|---|-----------|--------|---------|--------------|---------|
| 1 | Add boundary layer height (BLH) | ✅ Done | 0.632 | −9.67 | Adopted |
| 2 | Add 4 more countries | ✅ Done | 0.628 | −5.77 | Adopted |
| 3 | Per-region models | ✅ Done | 0.556* | — | Insight only |
| 4 | SHAP analysis | ✅ Done | — | — | Insight only |

*Weighted average across 7 regional models. Global model: 0.628.

---

## Experiment 1 — Boundary Layer Height

**Hypothesis:** Adding ERA5 boundary layer height (`blh_mean`) as a feature
will improve the model's ability to predict pollution accumulation, especially
extreme events where shallow BLH traps pollutants near the surface.

**Method:**
- Fetched ERA5 `boundary_layer_height` (same grid as main ERA5)
- Interpolated to station coordinates (`src/era5_blh_to_stations.py`)
- Loaded into `weather_blh` table
- Created `pm25_with_weather_blh` view
- Added `blh_mean` to numeric features

**Result:**

| Metric | Baseline | With BLH | Change |
|--------|----------|----------|--------|
| Test R² (tuned XGBoost) | 0.596 | **0.632** | +0.036 |
| Test RMSE | 3.180 | **3.032** | −0.148 |
| Test MAE | 2.137 | **2.005** | −0.132 |
| Extreme RMSE | 19.036 | **18.561** | −0.475 |
| Extreme bias | −10.95 | **−9.67** | +1.28 |

**All model classes improved** (Linear Regression: +0.048, RF: +0.044,
XGBoost: +0.037).

**Verdict:** ✅ **Adopted.** BLH is a first-order physical driver; the
improvement is unambiguous across every metric and every model class.

**Scripts:**
- `src/fetch_era5_blh.py` — download
- `src/era5_blh_to_stations.py` — interpolate
- `src/load_blh_to_mysql.py` — load
- `sql/10_combined_view_blh.sql` — combined view

---

## Experiment 2 — Extended Countries

**Hypothesis:** Adding 4 more European countries (Norway, UK, Romania, Turkey)
will increase extreme-value training samples, reducing the extreme-value
bias further.

**Method:**
- Extended SQL views to 12 countries / 7 regions (`pm25_analysis_ext`,
  `pm25_monthly_ext`)
- Fetched ERA5 for wider area (east to 46°E, covering Turkey)
- Interpolated to 1,127 stations (up from 906)
- Loaded `weather_era5_ext` and `weather_blh_ext` tables
- Built `pm25_with_weather_ext` combined view
- Retrained the model with the extended data

**Result:**

| Metric | BLH only (8 countries) | Extended (12 countries) | Change |
|--------|------------------------|-------------------------|--------|
| Test R² (tuned XGBoost) | 0.632 | 0.628 | −0.004 |
| Test RMSE | 3.032 | 3.691 | +0.659 |
| Extreme samples | 95 | **208** | +113 |
| Extreme RMSE | 18.56 | **17.13** | −1.43 |
| Extreme bias | −9.67 | **−5.77** | **+3.90** |

**Key finding:** Overall R² barely changed (−0.004, within noise), but
**extreme-value bias nearly halved** (−9.67 → −5.77). With 208 extreme
samples (vs 95), the model learned the high-pollution regime much better.

**Why R² stayed flat:** Turkey and Romania add high-variance samples that
are harder to predict. The model's relative accuracy is similar, but the
dataset is more diverse.

**Why RMSE increased:** The target range widened (more extreme values
in the test set). RMSE is not directly comparable across different test sets.

**Feature importance shift:** `region_Nordics` became the top feature (0.368),
followed by Eastern Europe (0.139) and Southeastern Europe (0.106). Norway's
very clean air makes the Nordic signal dominant.

**Verdict:** ✅ **Adopted.** The extreme-value improvement is the primary
goal, and the R² change is negligible. The 12-country / 7-region dataset
becomes the new working baseline for future experiments.

**Scripts:** `experiments/countries/`

**Data note:** Romania has only 6 qualifying PM2.5 stations after the
coverage filter (out of 729 station-years in the raw data). It is retained
for completeness, but Eastern Europe remains a Poland-dominated region.
The 12-country set is effectively Norway + Turkey + UK as real additions.

---

## Experiment 3 — Per-Region Models

**Hypothesis:** Different European regions have different pollution
drivers. Training one model per region may reveal which features
matter most where.

**Method:**
- Train 7 separate XGBoost models (one per region)
- Drop `region` from features (constant within each region)
- Fixed hyperparameters across all regions (isolates signal differences)
- Same temporal split as the global model
- Compare R², RMSE, and feature importance across regions

**Results:**

| Region | n_train | n_test | Test R² | Test RMSE |
|--------|---------|--------|---------|-----------|
| Eastern Europe | 3,545 | 1,527 | **0.721** | 3.73 |
| Central Europe | 21,112 | 8,995 | 0.664 | 2.14 |
| Nordics | 4,360 | 1,695 | 0.643 | 1.78 |
| Southeastern Europe | 4,060 | 1,143 | 0.552 | 7.89 |
| Southern Europe | 1,584 | 804 | 0.296 | 7.14 |
| Iberia | 8,499 | 4,091 | 0.280 | 3.16 |
| Western Europe | 1,118 | 64 | 0.197 | 3.38 |

**Weighted average R²: 0.556**
**Global model R²: 0.628**

**Key finding — Per-region models are worse overall.** They lose the
regional prior and train on less data. The global model, with `region`
as a feature, captures regional differences more efficiently.

### Feature importance varies dramatically by region

| Region | Top driver | Importance |
|--------|-----------|-----------|
| Eastern Europe | Temperature | 0.31 |
| Central Europe | Temperature | 0.16 |
| Iberia | **Traffic station** | 0.16 |
| Nordics | **Boundary layer height** | 0.16 |
| Southeastern Europe | Seasonality | 0.18 |
| Southern Europe | Seasonality | 0.16 |
| Western Europe | **Traffic station** | 0.16 |

**What this reveals:**

- **Eastern Europe:** Coal heating dominates. Temperature alone explains
  31% of predictive signal.
- **Iberia:** Local sources (traffic, urban areas) matter more than
  weather. Traffic station alone is 0.16.
- **Nordics:** The only region where boundary layer height is the top
  feature. In a clean region, physical trapping mechanisms matter most.
- **Southeastern Europe (TR):** Seasonality dominates — continental
  climate with strong winter/summer contrast.

**Verdict:** ⚠️ **Insight only, not adopted in production.**
The global model (R² = 0.628) outperforms the per-region ensemble
(R² = 0.556). But the per-region analysis reveals **what drives each
region** — a valuable narrative for the presentation.

**Scripts:** `experiments/per_region/per_region_models.py`
**Data:** `experiments/per_region/results.csv`, `feature_importance.csv`

---

## Experiment 4 — SHAP Analysis

**Hypothesis:** SHAP will explain *why* the extended model makes the predictions
it does, revealing directional relationships between features and PM2.5.

**Method:**
- Train the same XGBoost model as the extended version
- Compute SHAP values on 3,000 test samples
- Generate beeswarm, bar, and dependence plots

**Top 15 features by mean |SHAP|:**

| Rank | Feature | Mean \|SHAP\| |
|------|---------|--------------|
| 1 | longitude | 1.86 |
| 2 | year | 1.31 |
| 3 | **blh_mean** | **1.15** |
| 4 | temp_mean | 1.07 |
| 5 | latitude | 0.98 |
| 6 | pressure_mean | 0.62 |
| 7 | month_sin | 0.53 |
| 8 | month_cos | 0.52 |
| 9 | region_Eastern Europe | 0.49 |
| 10 | station_type_traffic | 0.48 |

**Key findings:**

1. **Geography dominates as a continuous gradient**, not discrete regions.
   `longitude` (#1) and `latitude` (#5) capture the spatial pattern more
   effectively than the 7 region labels.

2. **`year` is #2** — the long-term improvement trend is a major signal
   independent of any weather or station feature.

3. **`blh_mean` is #3** — validating the boundary layer height experiment.
   Three independent analyses (gain-based, per-region, SHAP) agree that
   BLH matters.

4. **Weather features collectively dominate.** BLH + temp + pressure +
   precip + dewpoint + wind sum to ~3.9 SHAP — larger than any single
   geographic signal.

**Caveat:** SHAP values are in standardized units. Wide-range features
(like longitude, spanning 56°) naturally produce larger values. Rankings
should be interpreted alongside the feature distributions.

**Verdict:** ✅ **Insight only.** SHAP doesn't change the model — it
explains it. The findings become a presentation chapter and README section.

**Outputs:** `experiments/shap/shap_summary.png`, `shap_bar.png`,
`shap_dependence_temp.png`, `shap_dependence_blh.png`,
`feature_importance.csv`