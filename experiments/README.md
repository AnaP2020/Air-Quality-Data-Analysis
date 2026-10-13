# Experiments Log

This folder documents the modeling experiments explored during the project.
Each experiment tested one hypothesis about improving the PM2.5 model.

**Baseline model:** 5 regions, 8 countries, no BLH. Test R² = 0.596.

**Final model:** 8 regions, 22 countries, with BLH. Test R² = 0.710.
Extreme-value bias reduced from −10.95 to −5.34 µg/m³.

---

## Summary Table

| # | Experiment | Status | Result | Verdict |
|---|-----------|--------|--------|---------|
| 1 | Add boundary layer height (BLH) | ✅ Done | R² 0.596 → 0.632 | Adopted |
| 2 | Extended country coverage (multi-stage) | ✅ Done | R² → 0.710, extreme bias halved | Adopted |
| 3 | Per-region models | ✅ Done | Weighted R² = 0.618 (vs 0.710 global) | Insight only |
| 4 | SHAP analysis | ✅ Done | Confirmed physics (longitude, year, BLH) | Insight only |
| 5 | Region ablation | ✅ Done | ΔR² = 0.003 (region removed, coords kept) | Diagnostic |
| 6 | Extreme-value remedies | ✅ Done | Quantile + log-target both failed to reduce bias | Not adopted |
| 7 | Hourly features | ✅ Done | Same-month = leakage; lagged = worse extremes | Rejected |

---

## Experiment 1 — Boundary Layer Height ✅ Adopted

**Hypothesis:** Adding ERA5 boundary layer height (`blh_mean`) as a feature
will improve the model's ability to predict pollution accumulation —
especially extreme events where a shallow BLH traps pollutants near the surface.

**Method:**
- Fetched ERA5 `boundary_layer_height` (same grid as main ERA5)
- Interpolated to station coordinates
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

## Experiment 2 — Extended Country Coverage (Multi-Stage) ✅ Adopted

**Hypothesis:** Adding more European countries will increase extreme-value
training samples, reducing the model's extreme-value bias.

**Method — extended in three stages:**

| Stage | Countries added | Countries total | Regions | Stations |
|-------|-----------------|-----------------|---------|----------|
| Baseline | — | 8 | 5 | 906 |
| Step 1 | NO, GB, RO, TR | 12 | 7 | 1,127 |
| Step 2 | BE, NL | 14 | 7 | 1,235 |
| **Step 3** | **CZ, SK, AT, GR, BA, MK, RS, XK** | **22** | **8** | **1,456** |

Step 3 introduced the **Western Balkans** as a distinct region — Europe's
dirtiest, with the most extreme PM2.5 values in the entire dataset.

**Method (all stages):**
- Extend SQL views with new country codes
- Fetch ERA5 weather for the wider area (no re-fetch needed after Step 1)
- Interpolate weather to new station coordinates
- Reload into MySQL
- Retrain the model

**Result — total effect of all country extensions:**

| Metric | Baseline (8 countries) | Final (22 countries) | Change |
|--------|----------------------|---------------------|--------|
| Test R² (tuned XGBoost) | 0.632 | **0.710** | +0.078 |
| Extreme samples | 95 | **438** | +343 |
| Extreme RMSE | 18.56 | **13.97** | −4.59 |
| Extreme bias | −9.67 | **−5.34** | +4.33 |

**Key finding:** Extended country coverage was the single largest driver of
extreme-value improvement. With 438 extreme samples instead of 95, the model
learned the high-pollution regime much more effectively.

**Why R² improved:** The Western Balkans provides extreme high values
(150+ µg/m³) that teach the model to predict the tail. Adding Nordic
countries (Norway, Finland) reinforces the clean end.

**Data note:** Romania has only 6 qualifying PM2.5 stations after the
coverage filter. Eastern Europe remains effectively a Poland-dominated
region.

**Verdict:** ✅ **Adopted.** The final dataset uses 22 countries across
8 regions.

**Scripts:** `experiments/countries/`

---

## Experiment 3 — Per-Region Models ⚠️ Insight Only

**Hypothesis:** Different European regions have different pollution
drivers. Training one model per region may reveal which features
matter most where.

**Method:**
- Train 8 separate XGBoost models (one per region)
- Drop `region` from features (constant within each region)
- Fixed hyperparameters across all regions
- Same temporal split as the global model
- Run on the **final 22-country dataset**

**Results:**

| Region | n_train | n_test | Test R² | Test RMSE |
|--------|---------|--------|---------|-----------|
| **Western Balkans** | 830 | 661 | **0.763** | 8.33 |
| Central Europe | 28,514 | 12,123 | 0.733 | 2.34 |
| Eastern Europe | 3,545 | 1,527 | 0.721 | 3.73 |
| Western Europe | 6,540 | 2,118 | 0.644 | 2.45 |
| Nordics | 4,360 | 1,695 | 0.643 | 1.78 |
| Southeastern Europe | 4,060 | 1,143 | 0.552 | 7.89 |
| Southern Europe | 2,062 | 986 | 0.335 | 6.69 |
| Iberia | 8,499 | 4,091 | 0.280 | 3.16 |

**Weighted average R²: 0.618** — worse than the global model (0.710).

**Key finding — Per-region models are worse overall.** They lose the
regional prior and train on less data. The global model, with `region`
as a feature, captures regional differences more efficiently.

### Feature importance varies dramatically by region

| Region | Top driver | Importance |
|--------|-----------|-----------|
| Central Europe | Temperature | 0.145 |
| Eastern Europe | Temperature | 0.309 |
| Iberia | **Traffic station** | 0.162 |
| Nordics | **Boundary layer height** | 0.158 |
| Southeastern Europe | Seasonality | 0.182 |
| Southern Europe | Rural-regional | 0.139 |
| **Western Balkans** | **Temperature** | **0.262** |
| Western Europe | Temperature | 0.147 |

**What this reveals:**

- **Western Balkans:** Temperature dominates (0.262) — coal heating + shallow
  BLH in winter make cold the strongest predictor.
- **Eastern Europe:** Temperature at 0.309 — Poland's coal-driven winters.
- **Iberia:** Local sources (traffic, urban) matter more than weather.
- **Nordics:** The only region where BLH is the top feature.
- **Southeastern Europe (TR):** Seasonality dominates.

**Verdict:** ⚠️ **Insight only, not adopted in production.**
The global model (R² = 0.710) outperforms the per-region ensemble
(R² = 0.618). But the per-region analysis reveals **what drives each
region** — a valuable narrative for the presentation.

**Scripts:** `experiments/per_region/per_region_models.py`
**Data:** `experiments/per_region/results.csv`, `feature_importance.csv`

---

## Experiment 4 — SHAP Analysis ⚠️ Insight Only

**Hypothesis:** SHAP will explain *why* the final model makes the predictions
it does, revealing directional relationships between features and PM2.5.

**Method:**
- Train the same XGBoost model as the final (22-country) version
- Compute SHAP values on 3,000 test samples
- Generate beeswarm, bar, and dependence plots

**Top 15 features by mean |SHAP|:**

| Rank | Feature | Mean \|SHAP\| |
|------|---------|--------------|
| 1 | longitude | 2.27 |
| 2 | year | 1.46 |
| 3 | **blh_mean** | **1.33** |
| 4 | latitude | 1.05 |
| 5 | temp_mean | 0.91 |
| 6 | month_cos | 0.68 |
| 7 | pressure_mean | 0.67 |
| 8 | month_sin | 0.61 |
| 9 | dewpoint_mean | 0.61 |
| 10 | precip_sum | 0.53 |
| 11 | station_area_urban | 0.48 |
| 12 | station_type_traffic | 0.43 |
| 13 | wind_mean | 0.33 |
| 14 | region_Western Balkans | 0.28 |
| 15 | region_Eastern Europe | 0.28 |

**Key findings:**

1. **Geography dominates as a continuous gradient**, not discrete regions.
   `longitude` (#1) and `latitude` (#4) capture the spatial pattern more
   effectively than region labels.

2. **`year` is #2** — the long-term improvement trend is a major signal
   independent of any weather or station feature.

3. **`blh_mean` is #3** — validating the boundary layer height experiment.
   Three independent analyses (gain-based, per-region, SHAP) agree that
   BLH matters.

4. **Weather features collectively dominate.** BLH + temp + pressure +
   precip + dewpoint + wind sum to **~4.5 SHAP** — larger than any single
   geographic signal.

**Caveat:** SHAP values are in standardized units. Wide-range features
(like longitude, spanning 56°) naturally produce larger values.

**Verdict:** ⚠️ **Insight only.** SHAP doesn't change the model — it
explains it. The findings become a presentation chapter and README section.

**Outputs:** `experiments/shap/shap_summary.png`, `shap_bar.png`,
`shap_dependence_temp_mean.png`, `shap_dependence_blh_mean.png`,
`feature_importance.csv`

---

## Experiment 5 — Region Ablation ✅ Diagnostic

**Hypothesis:** During review, a concern was raised that the model might be
relying on `region` as a lookup mechanism — memorizing regional averages
rather than learning generalizable patterns. If true, the model would not
be genuinely predictive.

**Method:**
- Train two variants with `region` removed
- **Variant A:** drop region, keep latitude and longitude
- **Variant B:** drop region, latitude, and longitude — leaving only weather,
  season, and station metadata
- Same temporal split and hyperparameters as production

**Result:**

| Variant | Features | Test R² | Δ vs production |
|---------|----------|---------|-----------------|
| Production | 14 (includes region) | 0.7098 | — |
| A: no region | 13 (lat/lon kept) | 0.7072 | −0.003 |
| B: no region, no lat/lon | 11 (weather + season only) | 0.3848 | −0.325 |

**Key finding:** Removing `region` while keeping coordinates changes
performance by 0.003 — noise. The model was not memorizing regional
averages; `region` is interchangeable with coordinates. Variant B shows
that geography is doing roughly half the predictive work — expected, since
location proxies for underlying emissions.

**Verdict:** ✅ **Diagnostic.** The concern is refuted. The model is
predictive for a known location, given coordinates and weather. It is not
a "weather alone" model — nor should it be.

**Scripts:** `experiments/no_region/no_region_experiment.ipynb`

---

## Experiment 6 — Extreme-Value Remedies ❌ Tested, Not Adopted

**Hypothesis:** The extreme-value bias (−5.34 µg/m³) might be reducible by
changing the training objective rather than the feature set.

**Two remedies tested:**

1. **Quantile regression.** Train XGBoost with
   `objective="reg:quantileerror"` at q=0.50 and q=0.95.
2. **Log-transformed target.** Train on `log1p(pm25)` and invert
   predictions with `expm1`.

**Result:**

- **Quantile q=0.95:** Overall test R² collapsed to −1.09 (worse than
  predicting the mean for every row). Extreme-value MAE improved by only
  0.07 µg/m³ — noise. Calibration was correct (98% of actuals fell below
  the q=0.95 prediction), so the model *behaved* as a quantile model —
  the tail simply wasn't predictable from these features.
- **Log target:** Overall R² regressed. Extreme-value metrics unchanged
  from production.

**Verdict:** ❌ **Not adopted.** The extreme-value bias is **informational,
not methodological**. The features available at monthly resolution —
weather, season, location, station type — do not contain the local-scale
signal needed to predict individual extreme episodes. Fixing this requires
finer temporal resolution (hourly meteorology), emissions inventories, or
satellite observations.

**Scripts:** `experiments/quantile/quantile_experiment.ipynb`

---

## Experiment 7 — Hourly Features ❌ Rejected (Leakage)

**Hypothesis:** Station-month features derived from hourly measurements
(daily max, days above 30 µg/m³, hourly std) will capture the daily-spike
signal that monthly averages miss — and reduce extreme-value bias.

**Method:** DuckDB aggregation over 4.5 GB of hourly EEA Parquet files
into station-month features, then two variants:

1. **Same-month features** — the aggregated features describe the *same*
   month as the target.
2. **Lagged features** — features shifted one month back, so the model
   predicts month *N* from month *N−1* hourly statistics.

**Result:**

- **Same-month:** R² = 0.924, extreme bias +0.26. **This is data leakage.**
  The features encode the target — the "improvement" is circular. Rejected
  immediately; not treated as a success.
- **Lagged:** R² = 0.730 (up from 0.710), but extreme-value bias got
  **worse** — from −5.34 to −7.11 µg/m³. The model improved overall but
  degraded on the cases it was meant to fix.

**Verdict:** ❌ **Rejected.** Documented as a negative result. The findings
confirm that hourly signal does exist, but it isn't accessible at the
monthly resolution the model operates at without leakage. A genuinely
different approach — daily prediction, or hourly forecasting — would be
required to use it honestly.

**Scripts:**
- `src/export_hourly_features.py` — DuckDB aggregation
- `experiments/hourly_features/experiment.ipynb` — both variants tested

**Data:** `data/processed/hourly_features.csv` (116,115 rows, 1,979 stations)

---

## Cross-References

| Where | What it shows |
|-------|--------------|
| `notebooks/03_modeling_pm25.ipynb` | Final model with all numbers |
| `notebooks/04_modeling_experiments.ipynb` | Full narrative of this journey |
| `notebooks/06_seasonal_analysis.ipynb` | Seasonal R² breakdown (post-model) |
| `experiments/baseline/` | Baseline model snapshot (R² = 0.596) |
| `experiments/blh/` | BLH experiment snapshot (R² = 0.632) |
| `experiments/countries/` | SQL views + interpolation scripts for the extended dataset |
| `experiments/per_region/` | Per-region model scripts + results |
| `experiments/quantile/` | Experiment 6 — extreme-value remedies |
| `experiments/no_region/` | Experiment 5 — region ablation |
| `experiments/hourly_features/` | Experiment 7 — hourly features (rejected) |
| `experiments/shap/` | SHAP plots + feature importance |