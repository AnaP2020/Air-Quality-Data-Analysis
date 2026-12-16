# Air Quality Across Europe: An End-to-End Analysis of PM2.5

**🔗 Live dashboard:** [europe-air-quality.streamlit.app](https://europe-air-quality.streamlit.app/)

An end-to-end data analytics and data science project analyzing **PM2.5 air
pollution** across **22 European countries, grouped into 8 regions**, from
2015 to 2023.

This project is framed as **analytics-first**: descriptive analysis (SQL,
statistical tests, geographic and seasonal patterns, chemical fingerprints)
carries the story, and a predictive model enters as the final analytical
layer — one tool for understanding drivers, not the frame.

---

**Executive summary.** PM2.5 — the air pollutant with the largest health burden
in Europe — varies 4.1× across regions (Western Balkans 26.6 vs. Nordics
6.5 µg/m³), and every region exceeds the WHO's 5 µg/m³ guideline. The regional
gap overwhelms the station-type gap: a rural background station in the Western
Balkans is dirtier than a roadside traffic station in Western Europe (23.2 vs.
12.2 µg/m³). The pollution axis runs east–west, not north–south, and boundary
layer height is the strongest physical driver. **Recommendation:** prioritize
regional-scale intervention (coal, heating, industry) over station-level fixes,
with intervention calendars that differ by region. **Caveat:** the tuned
XGBoost model (R² = 0.710 on held-out 2022–2023 data) underestimates extreme
events by ~5.3 µg/m³ — a data-scarcity problem, documented rather than fixed.

---

## Table of Contents

- [Business Problem](#business-problem)
- [Key Findings](#key-findings)
- [What I tested and rejected](#What-I-tested-and-rejected)
- [Data Sources](#data-sources)
- [Project Architecture](#project-architecture)
- [Repository Structure](#repository-structure)
- [Model Performance](#model-performance)
- [Methodology: Modeling Experiments](#methodology-modeling-experiments)
- [Data Limitations](#data-limitations)
- [Next steps](#Next-steps)
- [How to Reproduce](#how-to-reproduce)
- [Technologies Used](#technologies-used)
- [Author](#author)

---

## Business Problem

> *This project is structured as if commissioned by a European air quality
> policy team. The questions and methodology reflect real analytical work
> being done at the EEA and similar organizations.*

### The Client

A **European air quality policy team** (modeled on the European Environment
Agency and national environmental agencies).

### The Brief

Identify **where**, **when**, and **why** PM2.5 pollution is worst across
Europe — to prioritize intervention funding and design region-specific
policies.

### The Three Questions

1. **WHERE is the problem worst?**
   Which regions and countries have the highest PM2.5, and how big is the
   inequality between them?

2. **WHEN does it peak?**
   Do all regions follow the same seasonal pattern, or do different regions
   need different intervention calendars?

3. **WHY is it worst there?**
   Which factors — geography, weather, source type — drive PM2.5, and what
   can that tell us about where to intervene?

### Deliverables

| Deliverable | Purpose |
|-------------|---------|
| Regional inequality analysis | Priority ranking for intervention funding |
| Seasonal regime classification | Region-specific intervention timing |
| Baseline Trap analysis | Evidence that regional scale outweighs station scale |
| Chemical fingerprints (radar) | Source attribution, region by region |
| Predictive model (R² = 0.710) | Understanding drivers and testing scenarios |
| Interactive dashboard | Stakeholder access to findings |
| Data limitations report | Honest scoping of what the model can and cannot do |

### Why It Matters

PM2.5 is widely recognized as the air pollutant with the largest health
burden in Europe — linked to respiratory disease, cardiovascular problems,
and premature death. The WHO recommends annual concentrations **below 5
µg/m³**, but every region in this analysis exceeds that threshold.
Understanding which factors drive PM2.5, and how those factors differ by
region, allows policymakers to target interventions appropriately.

### Success Criteria

- A reproducible SQL + Python pipeline producing clean, analysis-ready data
- Statistically valid regional comparisons
- A model with R² ≥ 0.40 on held-out future data (2022–2023)
- A dashboard that communicates findings for non-technical stakeholders

---

## Key Findings

### 1. European PM2.5 varies 4.1× across regions

The gap between cleanest and dirtiest regions is **continental in scale**.

| Rank | Region | Mean PM2.5 | Countries |
|------|--------|-----------|-----------|
| 1 | **Western Balkans** | **26.59 µg/m³** | BA, MK, RS, XK |
| 2 | Southeastern Europe | 21.50 | TR |
| 3 | Eastern Europe | 19.49 | PL, RO |
| 4 | Southern Europe | 14.68 | IT, GR |
| 5 | Central Europe | 11.69 | FR, DE, CZ, SK, AT |
| 6 | Western Europe | 11.30 | GB, BE, NL |
| 7 | Iberia | 9.17 | PT, ES |
| 8 | **Nordics** | **6.49 µg/m³** | SE, FI, NO |

Kruskal-Wallis H = 20,505, p < 0.001. The regions differ significantly.

**Every region exceeds the WHO annual guideline of 5 µg/m³.** Even the
cleanest region, the Nordics, sits above the threshold.

### 2. The regional baseline dominates station type — "The Baseline Trap"

Where you are matters more than what kind of station you are.

| Station type | Region | Mean PM2.5 |
|---|---|---|
| **Background** (rural reference) | Western Balkans | **23.2 µg/m³** |
| **Traffic** (roadside) | Western Europe | **12.2 µg/m³** |

The Western Balkans' *rural baseline* exceeds every Western European
*traffic* station on the continent. The regional gap overwhelms the
source-type gap — which argues for regional-scale intervention (coal,
heating, industry) over station-scale fixes.

### 3. Four distinct seasonal regimes exist

Different regions need different intervention calendars:

- **Extreme winter peaks:** Western Balkans (Jan 52), Southeastern Europe
  (Nov 31), Eastern Europe (Jan 31) — coal-driven, health-critical
- **Moderate winter peaks:** Central and Southern Europe — heating + traffic
- **Winter-spring plateau:** Western Europe — flat from Jan to Apr, with a
  mild peak in February — heating-independent baseline
- **Low and stable:** Nordics and Iberia — 5–11 µg/m³ year-round, lacking
  the massive winter spikes of the East

### 4. The pollution gradient is east-west, not north-south

Spearman correlations: `longitude` (+0.38) is a stronger predictor than
`latitude` (+0.04). The main pollution axis runs west → east, not south → north.

### 5. Weather and physical conditions drive the model

Adding ERA5 weather features, **boundary layer height** (BLH), and 14 extra
countries **tripled** the model's explanatory power (R² 0.21 → **0.710**).

**Boundary layer height** — the atmospheric mixing layer — was the single
most effective feature addition, improving every model class. When the BLH
collapses (winter high-pressure systems), pollution concentrates near the
surface.

### 6. Three regions cross the dust threshold Annually — for three different reasons

The PM10/PM2.5 ratio — a fingerprint of particle size — reveals distinct
sources:

- **Nordics:** April spike to 3.5 — **spring road dust** from studded
  tires and winter sand.
- **Iberia:** summer rise to ~2.3 — **Saharan dust transport**.
- **Southeastern Europe (TR):** 2.0–3.0 through most of the year — local
  soil resuspension on top of coal combustion.
- **Western Balkans:** below 2.0 despite being Europe's most polluted
  region — the signature of **fine-particle coal combustion**.

### 7. Cities reveal the scale where policy happens

Across one city per country (the worst-polluted city in each), **no city
meets the WHO annual guideline of 5 µg/m³**. Sarajevo (29.6 µg/m³) is 5.4×
Stockholm (5.5).

### 8. Each region has a distinct chemical fingerprint

Regional pollutant ratios vs the European average:

| Region | PM2.5 | PM10 | SO₂ | NO₂ | O₃ |
|--------|-------|------|-----|-----|-----|
| Western Balkans | 2.15 | 1.65 | **3.49** | 0.92 | 0.84 |
| Southeastern Europe | 1.74 | 2.31 | 2.10 | 1.83 | 0.81 |
| Iberia | 0.74 | 0.85 | 0.70 | 0.78 | **1.09** |
| Western Europe | 0.92 | 0.94 | 0.34 | 1.07 | 0.93 |

- **Western Balkans:** coal signature (SO₂ = 3.49× the EU average)
- **Southeastern Europe (TR):** coal + traffic + dust
- **Iberia:** dust-influenced with elevated ozone
- **Western Europe:** traffic-dominant (NO₂ elevated, SO₂ low)
- **Nordics:** clean across all pollutants (SO₂ = 0.16×)

Same word, different sources. "Pollution" in the Balkans is coal;
"pollution" in Iberia is dust. The chemistry tells them apart.

### 9. The model is accurate everywhere — but R² is only meaningful where variance exists

Seasonal breakdown of model performance on the 2022–2023 test set:

| Season | R² | RMSE | Bias | Mean actual |
|--------|-----|------|------|-------------|
| Winter (Dec–Feb) | 0.726 | 4.98 | +0.47 | 13.92 |
| Spring (Mar–May) | 0.662 | 3.55 | −0.22 | 11.31 |
| Summer (Jun–Aug) | 0.500 | **2.23** | +0.44 | 8.43 |
| Autumn (Sep–Nov) | 0.629 | 3.45 | +1.18 | 9.46 |

**Summer has the LOWEST R² but the LOWEST RMSE.** R² is low because summer
variance is low, not because the model is bad there. The model is accurate
everywhere; R² is only meaningful where pollution varies.

Extreme-value performance concentrates in the cold months:

| Season | n | RMSE | Bias |
|--------|---|------|------|
| Winter | 282 | 14.65 | **−5.62** |
| Spring | 89 | 13.53 | **−6.87** |
| Autumn | 67 | 11.36 | −2.13 |
| Summer | ~0 | — | — |

January (−7.22) and March (−6.52) dominate the extreme bias — cold snaps
interacting with heating season, the seasonal structure that monthly
features can't fully capture.

### 10. Model limitations and honest scope

The tuned XGBoost achieves **R² = 0.710** on held-out future data
(2022–2023), with **extreme-value bias reduced to −5.34 µg/m³** (down from
−10.95 in the initial 2-region model). The model still underestimates the
worst pollution events — a data scarcity problem, not a modeling failure.

---

## What I tested and rejected

Three experiments shaped the final model more than anything I adopted. All
three are documented in full in `experiments/README.md`; the short versions
are below because they're the ones I'd talk about first.

**The model isn't memorizing regional averages.** A reviewer asked whether
`region` was acting as a lookup mechanism — memorizing regional means rather
than learning generalizable structure. I tested it with two ablations on the
same temporal split and hyperparameters. Removing region while keeping
coordinates changed test R² by 0.003 (0.7098 → 0.7072) — noise. Removing
coordinates too dropped R² by 0.325 (0.7098 → 0.3848). The concern was
refuted for the first variant and confirmed for the second: region is
interchangeable with coordinates, and geography does roughly half the
predictive work. That's expected — location proxies for underlying emissions
— and it means the model is predictive for a known location, not a
"weather alone" model.

**Three attempts to fix extreme-value bias failed.** The tuned model
underestimates PM2.5 ≥ 30 µg/m³ events by ~5.3 µg/m³. I tried quantile
regression (q=0.95), log-transformed targets, and hourly-derived features.
Quantile regression collapsed overall R² to −1.09 while improving extreme MAE
by 0.07 µg/m³ — noise, even though calibration was correct (98% of actuals
fell below the q=0.95 prediction). Log targets left extreme metrics unchanged.
The bias is informational, not methodological: only 438 of 24,344 test
samples are extreme, and the tail isn't predictable from these features. A
fix would need finer temporal resolution, emissions inventories, or satellite
observations — not a modeling change.

**A feature that gave R² = 0.924 was leakage.** Experiment 7 tested
station-month features derived from hourly measurements — daily max, days
above 30 µg/m³, hourly std — to capture the spike signal monthly averages
lose. The same-month version produced R² = 0.924 and extreme bias +0.26
µg/m³. I rejected it immediately: the features encode the target, so the
"improvement" is circular. The lagged version — features shifted one month
back, so the model predicts month N from month N−1 — was honest but made the
extreme bias worse (−5.34 → −7.11 µg/m³). Rejected both. The negative result
confirms hourly signal exists but isn't accessible at the monthly resolution
the model operates at without leakage. Using it honestly would require daily
prediction or hourly forecasting — a different project.

---

## Data Sources

This project uses two public datasets, both free and openly licensed.

### 1. European Environment Agency Air Quality In-Situ Measurement Station Data

**What it is:** Ground-level measurements of NO₂, O₃, PM10, PM2.5, and SO₂
from official European monitoring stations.

| Property | Value |
|----------|-------|
| Source | European Environment Agency, via Zenodo |
| URL | [zenodo.org/records/17085064](https://zenodo.org/records/17085064) |
| Version | v3 |
| Coverage | 2015–2023, pan-European |
| Format | Parquet (annual, monthly, and hourly aggregates) |
| Volume used | 6,944 station-years (annual) and 82,754 station-months (monthly) |

**Why this source:** Consistent, quality-controlled measurements with
documented **coverage metadata** (`cov_pm25`), allowing exclusion of
stations with incomplete records. The dataset is a benchmark used in
published air-quality research.

**Filtering applied:**
- Restricted to **22 focus countries**: PT, ES, FR, DE, IT, PL, SE, FI, NO, GB, RO, TR, BE, NL, CZ, SK, AT, GR, BA, MK, RS, XK
- Restricted to **mainland Europe** (latitude 35–72°N, longitude −10 to 46°E)
- Required **≥ 75% data coverage** for PM2.5 (standard for a valid annual mean)

**Final analysis set:** 1,456 stations × up to 108 months = **82,754 station-months**

### 2. ERA5 Reanalysis Weather Data

**What it is:** A **global atmospheric reanalysis** — the ECMWF's best-estimate
reconstruction of past weather using a physics-based model combined with
observations.

| Property | Value |
|----------|-------|
| Source | Copernicus Climate Data Store (ECMWF) |
| URL | [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu/) |
| Dataset | `reanalysis-era5-single-levels-monthly-means` |
| Coverage | 2015–2023, global, 0.25° × 0.25° grid |
| Variables used | 2m temperature, 2m dewpoint, 10m u/v wind, surface pressure, total precipitation, **boundary layer height** |

**Why this source:** Unlike station-based weather data (spatially sparse),
ERA5 provides **weather values at any coordinate**, so every PM2.5 station
receives a physically consistent weather estimate.

**Boundary layer height** was added as a separate variable after experiments
showed it improved the model — it captures the atmospheric mechanism that
concentrates pollutants near the surface.

**Why not Open-Meteo?** An initial attempt using Open-Meteo station data
proved insufficient: median distance from a PM2.5 station to its nearest
weather station was **92 km**, with 45% of stations over 100 km. ERA5
eliminates this problem entirely.

---

## Project Architecture

This project is framed as a **single analytics story** with a predictive
layer at the end. Both case-study tracks (analytics and data science) share
the same data layer and tell one coherent narrative.

### Narrative arc

question → data → geography → seasonality → mechanism → chemistry → scale
→ SQL evidence → predictive attempt → policy implication

The model enters as the final analytical layer, not the frame.

### Data Pipeline

![Data pipeline](reports/data_pipeline.png)

The pipeline flows through five stages:

**1. Data Acquisition**
- Download EEA Parquet files from Zenodo
- Download ERA5 NetCDF from Copernicus CDS (including boundary layer height)
- Export to CSVs with NULL-aware encoding

**2. Data Loading & Cleaning (Python + SQL)**
- Load raw tables into MySQL via portable Python loaders
- Apply coverage filters (≥ 75%) and mainland-Europe geographic bounds
- Handle blanks vs NULLs correctly

**3. Transformation & Joining (SQL)**
- Build annual and monthly analysis views
- Assign 8 regions across 22 countries
- Join ERA5 weather and boundary layer height to PM2.5 measurements

**4. Analysis & Modeling (Python)**
- Exploratory data analysis with statistical tests (Kruskal-Wallis, Spearman)
- City-level analysis (one city per country, worst-polluted in each)
- Multi-pollutant analysis (SO₂, NO₂, O₃)
- Weather and boundary-layer physics
- Seasonal R² breakdown
- Feature engineering (cyclical encoding, one-hot, scaling)
- Temporal train/test split (2015–2021 / 2022–2023)
- Train 4 models, tune the best, evaluate
- Seven supplementary experiments (BLH, extended countries, per-region,
  SHAP, region ablation, extreme-value remedies, hourly features)

**5. Communication (Streamlit + Slides)**
- Interactive dashboard for stakeholder exploration
- Presentation deck telling the analytical story

### Two Analytical Tracks

Both tracks share the same data layer, but they aren't equal partners. The
analytics track carries the story; the model is one tool within it.

| | **Analytics (primary)** | **Modeling (final layer)** |
|---|---|---|
| **Focus** | Descriptive analysis | Predictive understanding |
| **Methods** | SQL, statistical tests, geographic/seasonal/chemical patterns | ML, feature engineering |
| **Outputs** | KPIs, dashboard, findings | Tuned model (R² = 0.710) |
| **Rubric** | Case Study 2 | Case Study 1 |
| **Artifacts** | Streamlit dashboard, findings | Jupyter notebooks, `xgb_pm25_with_weather.joblib` |

Both converge on the same deliverable: **a coherent story about PM2.5
pollution across Europe, with actionable insights and a working prediction
tool.**

### Database Design

The schema follows an **analytical (OLAP) pattern** rather than a normalized
transactional (OLTP) pattern. This is a deliberate design choice.

**Primary keys** are defined on every table — composite keys that match the
natural grain of the data (`station_id, year, month` for monthly tables,
`station_id, year` for annual tables). This ensures no duplicate rows can be
silently inserted and keeps joins predictable.

**Relationships between tables** are expressed through **view-level joins**
rather than `FOREIGN KEY` constraints. For example,
`pm25_with_weather_ext` joins `pm25_monthly_ext` to the ERA5 tables using
`INNER JOIN` on `(station_id, year, month)`.

This pattern is standard in analytical databases for two reasons:

1. **Load performance.** Bulk inserts of 80k+ rows are significantly faster
   without FK checks at insert time.
2. **Load ordering.** FK constraints require parent rows to exist before
   child rows. Analytical pipelines typically load tables in parallel, then
   resolve relationships at query time.

The logical structure — primary keys and join relationships — is documented
in the schema diagram below.

![Database schema](reports/schema_diagram.png)

---

## Repository Structure

```text
Final Project/
├── README.md                       This file
├── requirements.txt                Python dependencies
├── app.py                          Streamlit dashboard (10 interactive tabs)
├── .env                            MySQL credentials (not tracked)
├── .gitignore                      Ignored files
│
├── app_data/                       Small artifacts used by the presentation
│   ├── radar_ratios.csv            Regional pollutant ratios (Why tab)
│   └── test_predictions.csv        24,344 test-period predictions (R² = 0.710)
│
├── data/                           Data (not tracked — regenerable)
│   ├── README.md                   Data source documentation
│   ├── raw/                        Source files
│   │   ├── annual.parquet          EEA annual aggregates
│   │   ├── monthly.parquet         EEA monthly aggregates
│   │   ├── airquality...hourly...zip   EEA hourly parquet (4.5 GB expanded)
│   │   ├── hourly/                 Expanded hourly parquet, 39 country folders
│   │   ├── era5_meteo.nc           ERA5 meteo (temp, wind, pressure)
│   │   ├── era5_precip.nc          ERA5 precipitation
│   │   ├── era5_blh.nc             ERA5 boundary layer height
│   │   └── era5_ext_*.nc           Extended ERA5 (all 22 countries)
│   └── processed/                  Intermediate CSVs
│       ├── annual_raw.csv
│       ├── monthly_raw.csv
│       ├── weather_era5.csv        Weather at station coordinates (5-region stage)
│       ├── weather_era5_ext.csv    Weather at station coordinates (22-country stage)
│       ├── weather_blh.csv         BLH at station coordinates (5-region stage)
│       ├── weather_blh_ext.csv     BLH at station coordinates (22-country stage)
│       ├── hourly_features.csv     Station-month hourly aggregates (Experiment 7)
│       └── dashboard/              CSV exports for the dashboard
│
├── sql/                            SQL pipeline (run in order)
│   ├── 01_create_schema.sql        Annual table
│   ├── 02_analysis_layer.sql       Annual analysis view
│   ├── 03_create_schema_monthly.sql
│   ├── 04_analysis_layer_monthly.sql
│   ├── 05_analysis_queries.sql     EDA queries
│   ├── 06_trend_analysis.sql       Year-over-year trend
│   ├── 07_dust_signature.sql       PM10/PM2.5 ratio analysis
│   ├── 08_create_weather_table.sql Weather table
│   ├── 09_combined_view.sql        Combined PM2.5 + weather view
│   ├── 10_combined_view_blh.sql    Combined view + BLH
│   ├── 11_window_functions.sql     Station ranking, YoY change, rolling averages
│   └── 12_extended_weather_tables.sql  DDL for the 22-country weather tables
│
├── src/                            Production pipeline scripts
│   ├── db.py                       MySQL connection
│   ├── export_to_csv.py            Parquet → CSV
│   ├── load_*_to_mysql.py          Portable Python loaders (annual, monthly,
│   │                               weather, BLH)
│   ├── fetch_era5.py               ERA5 meteo + precip download
│   ├── fetch_era5_blh.py           ERA5 BLH download
│   ├── fetch_weather.py            Legacy Open-Meteo fetcher (superseded)
│   ├── era5_to_stations.py         Grid → station interpolation (meteo)
│   ├── era5_blh_to_stations.py     Grid → station interpolation (BLH)
│   ├── era5_inspect.py             Diagnostic: inspect ERA5 NetCDF structure
│   ├── check_weather_coverage.py   Diagnostic: coverage checks
│   ├── export_dashboard_csvs.py    Dashboard CSV export
│   ├── export_demo_data.py         Test-set predictions → app_data/
│   ├── export_hourly_features.py   Hourly → station-month aggregates (Experiment 7)
│   ├── generate_title_map.py       Renders reports/europe_map.png
│   ├── radar_data.py               Computes app_data/radar_ratios.csv
│   └── radar_chart.py              Renders reports/radar_fingerprints.png
│
├── notebooks/                      Analysis notebooks
│   ├── 01_data_loading_and_check.ipynb   Data inspection
│   ├── 02_eda_air_quality.ipynb          EDA for 8 regions
│   ├── 03_modeling_pm25.ipynb            Final production model
│   ├── 04_modeling_experiments.ipynb     Experiment narrative
│   ├── 05_sql_findings.ipynb             Visuals for the SQL window-function queries
│   └── 06_seasonal_analysis.ipynb        Seasonal R² breakdown (per-month, per-season)
│
├── experiments/                    Modeling experiments
│   ├── README.md                   Full experiment log with verdicts
│   ├── baseline/                   Baseline model snapshot (R² = 0.596)
│   ├── blh/                        BLH experiment (R² = 0.632)
│   ├── countries/                  Extended-country pipeline (SQL, interpolation)
│   ├── no_region/                  Region-ablation test (predictive check)
│   ├── per_region/                 Per-region models (insight only)
│   ├── quantile/                   Quantile regression for extreme events
│   ├── hourly_features/            Experiment 7 — hourly aggregates (rejected)
│   ├── edgar/                      Experiment 8 — EDGAR emissions (weak signal)
│   └── shap/                       SHAP analysis + plots
│
├── models/                         Model artifact (tracked for deployment)
│   ├── README.md
│   └── xgb_pm25_with_weather.joblib
│
└── reports/                        Diagrams and images
    ├── data_pipeline.png
    ├── europe_map.png              Region map (slides 1, 3)
    ├── schema_diagram.png          Database schema (OLAP design)
    ├── radar_fingerprints.png      2×2 radar grid of regional fingerprints
    └── _radar_panels/              Four individual panels (intermediate)
```

**Reading order for reviewers:**

1. This README (you are here)
2. `notebooks/02_eda_air_quality.ipynb` — the analytical story
3. `notebooks/06_seasonal_analysis.ipynb` — the seasonal breakdown
4. `notebooks/03_modeling_pm25.ipynb` — the final model
5. `notebooks/04_modeling_experiments.ipynb` — the journey
6. `notebooks/05_sql_findings.ipynb` — SQL visuals
7. `sql/` and `src/` — the reproducible pipeline

---

## Model Performance

### Objective

Predict **monthly PM2.5 concentration** (µg/m³) using station metadata,
seasonal timing, geographic position, ERA5 weather, and boundary layer height.

### Validation Strategy

**Temporal train/test split** — train on 2015–2021 (58,410 rows), test on
2022–2023 (24,344 rows).

This is more honest than a random split because it mirrors the real use case:
predicting *future* pollution from *past* patterns. It also avoids the
optimistic bias that random splits introduce when data has temporal structure.

### Models Compared

| Model | Test RMSE | Test MAE | Test R² | Notes |
|-------|-----------|----------|---------|-------|
| Linear Regression (log) | 4.692 | 2.824 | 0.531 | Log-transformed target |
| Random Forest | 4.090 | 2.581 | 0.644 | Severe overfitting (train R² 0.977) |
| XGBoost (default) | 3.790 | 2.397 | 0.694 | Built-in shrinkage helps |
| **XGBoost (tuned)** | **3.691** | **2.331** | **0.710** | **Best model** |

### Model Progression Across the Project

| Configuration | Test R² |
|---------------|---------|
| 2 regions, no weather | 0.210 |
| 2 regions, with weather | 0.481 |
| 5 regions (8 countries), with weather | 0.596 |
| 5 regions, with weather + BLH | 0.632 |
| 7 regions (12 countries), with weather + BLH | 0.628 |
| 7 regions (14 countries), with weather + BLH | 0.645 |
| **8 regions (22 countries), with weather + BLH** | **0.710** |

**The three biggest contributors:**
1. **ERA5 weather features:** +0.27 R²
2. **Boundary layer height:** +0.04 R²
3. **Extended country coverage:** +0.08 R² (cumulative; the largest single jump came from adding the Western Balkans)

### Top Predictors (Feature Importance)

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | `region_Nordics` | 0.148 |
| 2 | `region_Western Balkans` | 0.123 |
| 3 | `region_Iberia` | 0.106 |
| 4 | `longitude` | 0.058 |
| 5 | `region_Eastern Europe` | 0.057 |
| 6 | `blh_mean` | 0.048 |
| 7 | `temp_mean` | 0.043 |
| 8 | `region_Southern Europe` | 0.041 |
| 9 | `latitude` | 0.039 |
| 10 | `region_Southeastern Europe` | 0.039 |

**Regional signals dominate** — three regional anchors (Nordics, Western
Balkans, Iberia) together account for ~38% of importance. Weather features
contribute meaningfully, and `blh_mean` entered the top 10 on the final model.

### Extreme-Value Performance

| Metric | Value |
|--------|-------|
| Number of extreme samples (PM2.5 ≥ 30) | 438 |
| RMSE on extreme samples | 13.97 µg/m³ |
| Bias on extreme samples | **−5.34 µg/m³** (underestimates) |

**The model systematically underestimates extreme events by ~5.3 µg/m³** —
down from ~11 in the initial 2-region model. Adding the Western Balkans
more than doubled the number of extreme samples (208 → 438), substantially
improving extreme prediction.

### Model Artifact

The tuned pipeline (preprocessing + XGBoost) is saved to:
`models/xgb_pm25_with_weather.joblib`

It can be loaded with `joblib.load()` and used to predict PM2.5 for any new
observation with the same feature schema.

---

## Methodology: Modeling Experiments

Beyond the baseline model, we tested **seven hypotheses** about improving
PM2.5 prediction. Each is documented in full in `experiments/README.md`.

### The country expansion (three stages)

The original 5-region model was extended in three stages:

| Stage | Countries added | Regions | Test R² | Extreme bias |
|-------|-----------------|---------|---------|--------------|
| Baseline | 8 | 5 | 0.596 | −10.95 |
| + BLH | 8 | 5 | 0.632 | −9.67 |
| + Extended set A | + NO, GB, RO, TR | 7 | 0.628 | −5.77 |
| + BE, NL | 12 → 14 | 7 | 0.645 | −5.94 |
| + CZ, SK, AT, GR, BA, MK, RS, XK | 14 → 22 | 8 | **0.710** | **−5.34** |

Each stage improved a specific weakness — first extreme-value bias, then
overall accuracy. The final expansion (adding the Western Balkans) delivered
the largest single jump in R².

### Experiment 1 — Boundary Layer Height ✅ Adopted

**Hypothesis:** Adding ERA5 boundary layer height as a feature will improve
the model, especially for extreme events.

**Result:** Test R² rose from 0.596 → 0.632. Every model class improved.
Extreme-value bias dropped from −10.95 → −9.67 µg/m³.

**Verdict:** Adopted. Boundary layer height is a first-order physical driver.

### Experiment 2 — Extended Countries ✅ Adopted

**Hypothesis:** Adding more European countries will increase extreme-value
training samples and reduce bias.

**Result:** Extreme-value bias nearly halved across all stages. Extreme
samples grew from 95 → 438. Overall R² reached 0.710.

**Verdict:** Adopted. The extreme-value improvement was the primary goal;
the R² gain was a bonus.

### Experiment 3 — Per-Region Models ⚠️ Insight Only

**Hypothesis:** Training one model per region will reveal which features
matter most where.

**Result:** Weighted-average per-region R² = 0.618 (worse than the global
0.710). The global model captures regional differences more efficiently.

**But the analysis revealed** that different regions have different top
drivers:
- **Eastern Europe:** temperature (coal heating)
- **Iberia:** traffic station (local sources)
- **Nordics:** boundary layer height (physical trapping)

**Verdict:** Not adopted for production. Kept as insight for policy
interpretation.

### Experiment 4 — SHAP Analysis ✅ Insight Only

**Hypothesis:** SHAP will explain *why* the model predicts what it does.

**Result:** SHAP confirmed the physics — `blh_mean`, `temp_mean`, and `year`
are top signals. Geography (`longitude`) dominates as a continuous gradient,
not discrete regions.

**Verdict:** Insight only. SHAP doesn't change the model — it explains it.

### Experiment 5 — Region Ablation ✅ Diagnostic

**Hypothesis:** During review, a concern was raised that the model might be
relying on `region` as a lookup mechanism — memorizing regional averages
rather than learning generalizable patterns. If true, the model would not
be genuinely predictive.

**Method:** Train two variants with `region` removed. Variant A keeps
latitude and longitude. Variant B drops both, isolating the effect of
geography entirely. Same temporal split, same hyperparameters as production.

**Result:**

| Variant | Features | Test R² | Δ vs production |
|---------|----------|---------|-----------------|
| Production | 14 (includes region) | 0.7098 | — |
| A: no region | 13 (lat/lon kept) | 0.7072 | −0.003 |
| B: no region, no lat/lon | 11 (weather + season only) | 0.3848 | −0.325 |

**Verdict:** The concern is refuted. Removing `region` while keeping
coordinates changes performance by 0.003 — noise. The model was not
memorizing regional averages; `region` is interchangeable with coordinates.
Variant B confirms that geography is doing roughly half the predictive
work — expected, since location proxies for underlying emissions.

This experiment demonstrates the model is **predictive for a known
location**, given coordinates and weather. It is not a "weather alone"
model — nor should it be.

### Experiment 6 — Extreme-Value Remedies ❌ Tested, Not Adopted

**Hypothesis:** The extreme-value bias (−5.34 µg/m³) might be reducible by
changing the training objective rather than the feature set.

**Two remedies tested:**

1. **Quantile regression.** Train XGBoost with
   `objective="reg:quantileerror"` at q=0.50 and q=0.95.
2. **Log-transformed target.** Train on `log1p(pm25)` and invert
   predictions with `expm1`.

**Result:**

- **Quantile q=0.95:** Overall test R² collapsed to −1.09. Extreme-value
  MAE improved by only 0.07 µg/m³ — noise. Calibration was correct
  (98% of actuals fell below the q=0.95 prediction), so the model *behaved*
  as a quantile model — the tail simply wasn't predictable from these
  features.
- **Log target:** Overall R² regressed. Extreme-value metrics unchanged
  from production.

**Verdict:** Not adopted. The extreme-value bias is **informational, not
methodological**. Fixing this requires finer temporal resolution (hourly
meteorology), emissions inventories, or satellite observations.

### Experiment 7 — Hourly Features ❌ Rejected (Leakage)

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

**Verdict:** Not adopted. Documented as a negative result. The findings
confirm that hourly signal does exist, but it isn't accessible at the
monthly resolution the model operates at without leakage. A genuinely
different approach — daily prediction, or hourly forecasting — would be
required to use it honestly.

### What We Learned

1. **Physics matters.** Boundary layer height — a first-order physical
   driver — was the most effective single feature addition.
2. **More data helps extremes.** Adding countries more than quadrupled
   extreme samples and halved extreme bias.
3. **The global model beats specialization.** Per-region models were worse
   on average — the region feature already captures what matters.
4. **Explainability adds value.** SHAP confirmed the physics and revealed
   the continuous spatial gradient behind regional differences.
5. **Leakage can look like success.** A same-month hourly feature produced
   R² = 0.924 — and was completely invalid. The lagged version was honest
   but didn't help.

---

## Data Limitations

### Temporal Coverage Gaps

Two regions have incomplete year coverage in the EEA dataset:

| Region | Coverage | Missing |
|--------|----------|---------|
| **Southeastern Europe (TR)** | 2015–2022 | 2023 not yet published |
| **Western Europe** | 2015–2023 | Continuous (BE + NL fill UK gaps) |

**Within Western Europe:** The UK has substantial gaps — solid data 2015–2019,
none in 2020–2021, and only token coverage 2022–2023. This likely reflects
post-Brexit changes to EEA reporting. Belgium and the Netherlands provide
**continuous 2015–2023 coverage**, so the regional trend line remains intact.

**How we handled this:**
- Documented the gaps rather than imputing values
- Preserved UK data for training (2015–2019 is still valid signal)
- Noted the gaps in the dashboard caption and in the notebooks

### Other Limitations

**1. Extreme-value prediction.**
The model underestimates extreme PM2.5 events (bias −5.34 µg/m³). This is a
data scarcity problem, not a modeling failure — only 438 of 24,344 test
samples fall in the extreme range. Three remedies were tested (quantile
regression, log-target transformation, hourly features) and none reduced
the bias without degrading overall performance. This confirms the limitation
is informational rather than methodological.

**2. Monthly aggregation.**
The model operates on monthly averages. Daily pollution spikes (from
temperature inversions, dust events, or wildfire smoke) are averaged out.

**3. Station-type composition varies by region.**
Iberia has 27% industrial stations; Eastern Europe has 86% background
stations. This compositional difference affects regional averages. We
documented it via chi-square testing (Cramér's V = 0.28).

**4. Sample size varies across regions.**
The Western Balkans has 52 stations, Southern Europe has 81, and Iberia has
202. Smaller regions have noisier regional averages — Bosnia in particular
is represented by only 16 stations.

**5. Feature importance is not causation.**
The model identifies statistical associations. "Temperature matters" does
not mean "if we raise temperature, PM2.5 falls" — it means the two are
correlated across the historical record.

### How These Limitations Are Communicated

- **In the presentation:** a dedicated "Know the Limits" slide
- **In the dashboard:** captions and disclaimers on the trend chart and
  scenario comparison tool
- **In the notebooks:** findings sections explicitly discuss model bias

---

## Next steps

Four directions, ranked by how each builds on the previous one.

**1. Emissions inventories — tested (Experiment 8).** The ablation test
showed geography does roughly half the predictive work — because location
proxies for emissions. EDGAR v8.1 annual PM2.5 grids were sampled at all
1,456 stations and added as a feature: R² moved only 0.708 → 0.714, EDGAR
importance was 0.011, and region importance did not shrink (the apparent
jump was seed noise). Real annual emissions add almost nothing on top of
geography + weather + region. The next version would need seasonal
(monthly) emission profiles or sector detail — not annual totals.

**2. Source apportionment via PMF, next.** The chemical fingerprints
in the current analysis are ratios relative to the EU average — useful
for distinguishing coal from dust, but ad-hoc. Positive Matrix
Factorization on the multi-pollutant data would give quantitative
source contributions per region, replacing heuristic ratios with a
method that's standard in the field.

**3. Daily resolution, not hourly features.** Experiment 7 already
tested hourly-derived features added to the monthly model — the
same-month version leaked (R² = 0.924, rejected), and the lagged
version didn't fix the extreme-value bias. The honest path is a
different model at a different grain: predict daily PM2.5 from daily
ERA5 + daily station data, which is where the inversion-driven spikes
the monthly model can't see actually live.

**4. Satellite observations, to close the coverage gaps.** The
Western Balkans has 52 stations; Iberia has 202. MODIS or Sentinel-5P
aerosol data provides continuous spatial coverage where the station
network is thin — and would let the analysis extend beyond the
station-filtered regions entirely.

---

## Extension: Population-Weighted Exposure

*Added after the core project was completed. This extension does not change
the core findings, the model, or the limitations above — it adds one new
analysis layer on top.*

The core analysis weights every station equally. The policy question is
what the *average person* breathes. This extension recomputes regional
PM2.5 means with each station weighted by the population it represents:

- 1,425 stations in 20 countries weighted by Eurostat NUTS-3 population
  (2020; 2019 for the UK)
- 31 stations (Bosnia and Herzegovina, Kosovo, 2 UK, 1 Spain) weighted by
  the GHSL 1 km population grid, because those stations have no NUTS-3
  match or population value

**Result:** the regional ranking is unchanged, but the levels move —

| Region | Station-weighted | Population-weighted | Change |
|---|---|---|---|
| Western Balkans | 26.59 | 24.21 | −9.0% |
| Southern Europe | 14.68 | 16.58 | +12.9% |
| Nordics | 6.49 | 6.34 | −2.3% |

The Western Balkans' station mean overstates population exposure (dirtiest
stations sit in sparse coal valleys); Southern Europe's understates it
(population concentrates in polluted areas). The Nordics' low average is
not a sparse-population artifact. The max/min regional gap narrows from
4.10× to 3.82×.

**Coverage caveat:** the weighted means describe the *monitored* population
— residents of NUTS-3 regions containing at least one station. Coverage
ranges from 100% (Czechia, Slovakia) to under 25% (Italy, Romania, UK).

**Full method, coverage table, figures and interpretation:**
[`notebooks/07_population_weighted_exposure.ipynb`](notebooks/07_population_weighted_exposure.ipynb)

Pipeline: `src/build_population_weights.py` → `data/processed/station_population_weights.csv`;
`src/population_weighted_analysis.py` → `app_data/region_population_weighted.csv`.


Raw inputs for the extension (not tracked, same as the core data):

- NUTS-3 boundaries: `https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_03M_2021_4326.geojson` → `data/raw/nuts/`
- NUTS-3 population: `https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/DEMO_R_PJANAGGR3?format=TSV` → `data/raw/nuts/pop_nuts3.tsv`
- GHSL population tiles `R4_C18`, `R5_C19`, `R5_C20`, `R5_C21` (GHS-POP E2020, 4326, 30ss): `https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_4326_30ss/V1-0/tiles/` → unzip to `data/raw/ghsl/`

---

## Extension: Inequality Across and Within Regions

*Added after the core project was completed. Does not change the core findings.*

The brief asked "how big is the inequality between them" — the core project
never put a number on it. This extension quantifies inequality two ways
(population-weighted, reusing the station weights above) and decomposes it
to answer: *is the problem regional scale, or does it live inside regions?*

**Result** (1,456 stations' long-term means):

- **Gini 0.245** (unweighted 0.234) — moderate inequality, weighting-invariant.
- **Theil T = 0.0979 = between 0.0607 (62.0%) + within 0.0372 (38.0%)** —
  the exact decomposition. Most inequality is between regions (quantifying
  the Baseline Trap), but 38% lives inside regions where regional averages
  hide it.
- **Most internally unequal:** Western Balkans (Gini 0.186); most homogeneous:
  Western Europe (0.085).
- **Burden vs population:** Western Balkans carry **1.68×** their population
  share of PM2.5 mass; Southeastern Europe (Turkey) carries **26.4%** of the
  mass with 16.8% of the population; the Nordics carry **0.46×**.

Full method, decomposition, charts and caveats:
[`notebooks/08_inequality_analysis.ipynb`](notebooks/08_inequality_analysis.ipynb)

Pipeline: `src/inequality_analysis.py` → `app_data/region_inequality.csv`,
`app_data/region_inequality_by_region.csv`.

---

## Extension: Exposure Above the WHO Guideline

*Added after the core project was completed. Does not change the core findings.*

The core project states that every region exceeds the WHO annual guideline
of 5 µg/m³ — this extension quantifies it: how many people are above the
line, and by how much? Descriptive only; no causal claim about health.

**Result** (population-weighted, 1,456 stations' long-term means):

- **98.6%** of the monitored population lives above 5 µg/m³ (98.3% of
  stations unweighted).
- **Population-weighted mean: 13.97 µg/m³** — 8.97 µg/m³ above the guideline.
  Weighting raises the overall mean by +1.22 µg/m³ (+9.6%) because population
  concentrates in the dirtier places.
- **Five of eight regions are 100% above the guideline**; only Central Europe
  (99.8%), Iberia (99.1%) and the Nordics (77.5%) have anyone below it.
- Exceedance ranges from **18.47 µg/m³** (Western Balkans) to **1.48 µg/m³**
  (Nordics).

Full method, per-region table and chart:
[`notebooks/09_who_exceedance.ipynb`](notebooks/09_who_exceedance.ipynb)

Pipeline: `src/who_exceedance.py` → `app_data/who_exceedance.csv`.

---

## How to Reproduce

This project is fully reproducible from public data sources. Follow the
steps below to rebuild the pipeline, model, and dashboard from scratch.

### Quick start (Makefile)

The pipeline is wrapped in a Makefile — the five targets below run the
same commands as the detailed steps further down:

```bash
make setup    # install dependencies from requirements.txt
make data     # check that raw downloads are present (see data/README.md)
make db-init  # full DB rebuild: schema → views → load (destructive, ~2 min)
make model    # re-execute notebook 03 (retrains and saves the model)
make app      # launch the Streamlit dashboard locally
```

`make db-init` drops and recreates all tables, then reloads them from the CSVs in `data/processed/`. Use `make views` to refresh views only (safe, no data loss).

`make data` does not download anything — EEA and ERA5 both require manual
steps (download, license acceptance, CDS authentication). It prints
what's expected and lists what's currently in `data/raw/`.

---

### Prerequisites

- **Python 3.13+**
- **MySQL 8.0+** (server running locally)
- **VS Code** (recommended) or any Python IDE
- **Copernicus CDS account** (free) — for ERA5 weather data

### Step 1 — Clone the Repository

```bash
git clone https://github.com/AnaP2020/Final_Project_-air_quality.git
cd Final_Project_-air_quality
```

### Step 2 — Create a Python Environment

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

### Step 3 — Set Up MySQL

Create the database and user:

```sql
CREATE DATABASE air_quality;
CREATE USER 'aq_user'@'localhost' IDENTIFIED BY 'your_password_here';
GRANT ALL PRIVILEGES ON air_quality.* TO 'aq_user'@'localhost';
FLUSH PRIVILEGES;
```

Create `.env` in the project root:

```
MYSQL_USER=aq_user
MYSQL_PASSWORD=your_password_here
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_DB=air_quality
```

### Step 4 — Download Source Data

**EEA Air Quality Data:**

1. Visit [zenodo.org/records/17085064](https://zenodo.org/records/17085064)
2. Download `annual.parquet`, `monthly.parquet`, and the hourly zip
3. Place them in `data/raw/`
4. Expand the hourly zip into `data/raw/hourly/` (needed for Experiment 7 only)

**ERA5 Weather Data:**

1. Register at [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu/)
2. Accept the ERA5 licence
3. Create `~/.cdsapirc` with:
   ```
   url: https://cds.climate.copernicus.eu/api
   key: YOUR-PERSONAL-ACCESS-TOKEN
   ```

### Step 5 — Build the Pipeline

**Stage 1 — Export raw data to CSV:**

```bash
python -m src.export_to_csv
```

**Stage 2 — Load into MySQL:**

```bash
python -m src.load_annual_to_mysql
python -m src.load_monthly_to_mysql
```

**Stage 3 — Build the SQL views (in order):**

```sql
source sql/01_create_schema.sql;
source sql/02_analysis_layer.sql;
source sql/03_create_schema_monthly.sql;
source sql/04_analysis_layer_monthly.sql;
source sql/08_create_weather_table.sql;
```

**Stage 4 — Fetch and interpolate ERA5 (extended area):**

```bash
python -m experiments.countries.fetch_era5_ext
python -m experiments.countries.fetch_era5_ext_blh
python -m src.fetch_era5_blh
python -m experiments.countries.interpolate_weather_ext
```

**Stage 5 — Load weather tables:**

```bash
python -m experiments.countries.load_weather_ext
python -m experiments.countries.load_blh_ext
```

**Stage 6 — Build the combined view:**

```sql
source experiments.countries/01_extended_annual_view.sql;
source experiments.countries/02_extended_monthly_view.sql;
source experiments.countries/03_combined_view_ext.sql;
```

**Stage 7 — Run the notebooks:**

Open and run in sequence:

1. `notebooks/01_data_loading_and_check.ipynb`
2. `notebooks/02_eda_air_quality.ipynb`
3. `notebooks/03_modeling_pm25.ipynb` — this saves the trained model
4. `notebooks/04_modeling_experiments.ipynb`
5. `notebooks/06_seasonal_analysis.ipynb`

**Stage 8 — Regenerate slide artifacts:**

```bash
python -m src.export_demo_data         # app_data/test_predictions.csv
python -m src.radar_data               # app_data/radar_ratios.csv
python -m src.generate_title_map       # reports/europe_map.png
python -m src.radar_chart              # reports/radar_fingerprints.png
```

**Stage 9 — Run the dashboard:**

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.

### Optional — Experiment 7 (hourly features)

Only needed if you want to reproduce the rejected experiment:

```bash
python -m src.export_hourly_features
```

Then open `experiments/hourly_features/experiment.ipynb`.

### Note on `LOAD DATA LOCAL INFILE`

The older SQL load scripts used `LOAD DATA LOCAL INFILE` with hard-coded
paths. These have been replaced by portable Python loaders
(`src/load_*.py`) that resolve paths relative to the script location.

### Reproducibility Notes

- **Random seeds are set** (`random_state=42`) in all modeling steps.
- **All data is public and free.** No API keys or paid services required.
- **The temporal split (2015–2021 train / 2022–2023 test)** ensures
  model evaluation reflects real forecasting conditions.
- **The `data/` folder is not tracked in git.** All files are regenerable.
- **`app_data/` is tracked** — small CSVs that let the presentation render
  without a database.

---

## Technologies Used

### Data & Storage

| Technology | Purpose |
|------------|---------|
| **MySQL 8.4** | Relational database — raw tables, analysis views, combined views |
| **MySQL Workbench** | GUI for database exploration |
| **DuckDB** | Ad-hoc Parquet inspection and hourly aggregation |
| **Parquet** | Columnar storage format for source EEA data |
| **NetCDF** | Gridded format for ERA5 weather data |
| **CSV** | Intermediate format between Python and MySQL |

### Python Stack

| Package | Purpose |
|---------|---------|
| **pandas** | Tabular data manipulation |
| **numpy** | Numerical operations |
| **scipy** | Statistical tests (Kruskal-Wallis, Shapiro-Wilk, Spearman) |
| **sqlalchemy** | Database connection layer |
| **pymysql** | MySQL driver |
| **python-dotenv** | Load credentials from `.env` |
| **xarray** | Read and interpolate NetCDF (ERA5) |
| **netCDF4** | Underlying NetCDF backend |
| **cdsapi** | Copernicus CDS API client |
| **duckdb** | In-process SQL engine for hourly aggregation |
| **scikit-learn** | ML pipelines, preprocessing, model evaluation |
| **xgboost** | Gradient boosting model |
| **shap** | Model explainability |
| **joblib** | Model persistence |
| **matplotlib** | Static plots (notebooks) |
| **seaborn** | Statistical visualizations |
| **plotly** | Interactive charts (dashboard + presentation) |
| **streamlit** | Interactive web dashboard |
| **jupyter** | Notebook environment |

### SQL Techniques Used

- **Joins** — combining annual/monthly tables with weather data
- **CTEs (`WITH`)** — consistent-station subsetting, composition checks
- **Window functions** — ranking, partitioning by region
- **Aggregations** — `GROUP BY` with `AVG`, `COUNT`, `STDDEV`
- **Conditional logic** — `CASE WHEN` for region labeling
- **Views** — layered data transformations
- **`NULLIF`** — safe division in ratio computations

### Machine Learning Techniques

- **Temporal train/test split** — prevents data leakage across time
- **ColumnTransformer pipeline** — mixed numeric/categorical preprocessing
- **StandardScaler** — feature standardization
- **OneHotEncoder** — categorical encoding (with `drop="first"`)
- **Cyclical encoding** — sin/cos transformation for month
- **Target leakage prevention** — excluding co-measured pollutants
- **Model comparison** — Linear Regression, Random Forest, XGBoost
- **Hyperparameter tuning** — `RandomizedSearchCV` with 5-fold CV
- **Evaluation metrics** — RMSE, MAE, R², extreme-value bias
- **Feature importance** — gain-based and SHAP
- **Ablation testing** — isolated effect of region and coordinates
- **Log-transform** — for the Linear Regression baseline

### Communication

| Tool | Purpose |
|------|---------|
| **Streamlit** | Interactive dashboard + presentation mode |
| **Jupyter Notebooks** | Analytical narrative and reproducible code |
| **draw.io** | Data pipeline diagram |
| **Markdown** | Project documentation |
| **Git & GitHub** | Version control and portfolio hosting |

---

## Author

**Ana Preto**
Data Analytics Student — Ironhack Bootcamp, 2026

| | |
|---|---|
| **GitHub** | [@AnaP2020](https://github.com/AnaP2020) |
| **Project Repository** | [Final_Project_-air_quality](https://github.com/AnaP2020/Final_Project_-air_quality) |

---

## Acknowledgements

- **European Environment Agency** — for providing open, quality-controlled
  air quality data via Zenodo.
- **ECMWF / Copernicus Climate Data Store** — for ERA5 reanalysis data.
- **Open-Meteo** — for the free weather API used during the project's
  exploratory phase (later superseded by ERA5).
- **Ironhack instructors and cohort** — for structure, feedback, and support.

---

## License

This project is released under the **MIT License** — you are free to use,
modify, and distribute the code with attribution.

The **data** used in this project is subject to the licenses of the original
providers:

- **EEA Air Quality Data** — see the [Zenodo record](https://zenodo.org/records/17085064)
- **ERA5 Reanalysis** — see the [Copernicus licence](https://cds.climate.copernicus.eu/)

---

## Methodology Note

This project was completed as a solo capstone for the Ironhack Data Analytics
Bootcamp. An AI assistant was used as a **tutor** — for debugging, concept
explanations, and code structure guidance.

**All analytical decisions, interpretations, and code were run and understood
by the author.** The pipeline is reproducible end-to-end from public data.

---

*Last updated: October 2026*