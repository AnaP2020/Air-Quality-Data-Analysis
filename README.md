# Air Quality in Iberia and Central Europe: An End-to-End Analysis

An end-to-end data analytics and data science project analyzing **PM2.5 air
pollution** across **mainland Portugal, Spain, France, and Germany** from
2015 to 2023.

This project combines **descriptive analytics** (SQL, statistical tests, and
a Tableau dashboard) with **predictive modeling** (machine learning) to answer
two questions:

1. **What drives PM2.5 variation across Europe?**
2. **Can we predict future PM2.5 levels using station metadata and weather data?**

---

## Table of Contents

- [Business Problem](#business-problem)
- [Key Findings](#key-findings)
- [Data Sources](#data-sources)
- [Project Architecture](#project-architecture)
- [Repository Structure](#repository-structure)
- [Model Performance](#model-performance)
- [How to Reproduce](#how-to-reproduce)
- [Technologies Used](#technologies-used)
- [Author](#author)

---

## Business Problem

### The Issue

Fine particulate matter (PM2.5) is one of the most harmful air pollutants,
linked to respiratory disease, cardiovascular problems, and premature death.
The WHO recommends annual PM2.5 concentrations **below 5 µg/m³**, but most
European urban areas exceed this threshold.

### The Questions

This project investigates three questions:

1. **Do southern (Iberia) and central (France, Germany) European regions
   have different PM2.5 patterns?** Are they driven by the same sources?

2. **How has PM2.5 changed over time?** Is the improvement real, or an
   artifact of monitoring network changes?

3. **What predicts PM2.5?** How much can weather variables improve a
   predictive model?

### Why It Matters

Understanding **which factors drive PM2.5** — and how those factors differ
by region — allows policymakers to target interventions appropriately:
winter heating rules in Central Europe vs. dust-event alerts in Iberia.

### Success Criteria

- A reproducible SQL pipeline that produces clean, analysis-ready data
- Statistically valid regional comparisons
- A model with R² ≥ 0.30 on held-out future data (2022–2023)
- A dashboard that communicates findings for non-technical stakeholders

---

## Key Findings

### 1. Two distinct pollution regimes

Iberia and Central Europe show **fundamentally different seasonal patterns**,
revealing different pollution sources.

| Region | Seasonal peak | Likely driver |
|--------|--------------|---------------|
| **Central Europe** | Winter (February: 14.25 µg/m³) | Anthropogenic — heating + traffic |
| **Iberia** | Summer (July: 9.27 µg/m³) | Natural — Saharan dust transport |

**July is the only month when Iberia exceeds Central Europe** in PM2.5.
This crossover is the signature of a dust-dominated rather than
combustion-dominated regime.

### 2. The regional gap is real, not compositional

Central Europe's average PM2.5 is **~17% higher** than Iberia's
(10.69 vs 9.17 µg/m³; Mann-Whitney U, p < 0.001).

Crucially, the gap holds **within every station type**:

| Type | Central Europe | Iberia | Gap |
|------|----------------|--------|-----|
| background | 10.17 | 8.59 | +18% |
| industrial | 11.56 | 8.78 | +32% |
| traffic | 11.61 | 10.23 | +13% |

Central Europe's *background* stations (10.17) exceed Iberia's *industrial*
stations (8.78). The regional baseline dominates the local station type.

### 3. Both regions improved, but the trend is not monotonic

From 2015 to 2023, PM2.5 fell in both regions — but the pattern reveals
the impact of external shocks:

- **Central Europe:** 13.29 → 8.81 µg/m³ (−34%, using consistent stations)
- **Iberia:** 9.93 → 8.32 µg/m³ (−16%)
- **2020 dip:** COVID-19 lockdowns reduced both regions
- **2022 rebound:** Post-COVID recovery plus the European energy crisis

The composition-bias check (restricting to stations present in all 9 years)
confirms the trend is **real**, not an artifact of new clean stations
entering the network.

### 4. Weather is the strongest predictor of PM2.5

Adding ERA5 weather data to the model **more than doubled** its explanatory
power on held-out future data:

| Metric | Without weather | With weather | Change |
|--------|----------------|--------------|--------|
| Test R² | 0.210 | **0.481** | **+129%** |
| Test RMSE | 3.495 | **2.664** | −24% |
| Test MAE | 2.568 | **1.983** | −23% |

**Temperature alone** became the single most important predictor (importance
0.125), exceeding every station characteristic and even the regional label.
Weather features collectively contributed **~29% of total predictive signal**.

### 5. Traffic is the dominant local source — but region matters more

Traffic stations show the highest PM2.5 in *both* regions, confirming road
transport as the universal local problem. But the *regional baseline* shifts
the entire distribution: a "clean" background site in Central Europe can be
dirtier than an industrial site in Iberia.

### 6. The dust fingerprint: PM10/PM2.5 ratio

The ratio of PM10 to PM2.5 is a fingerprint of pollution source:

- **Anthropogenic** sources (traffic, heating): ratio ~1.0–1.5
- **Mineral dust** sources (Sahara): ratio >2.0

| Region | Winter | Summer |
|--------|--------|--------|
| Central Europe | 1.38–1.51 | 1.85–1.99 |
| Iberia | 1.68–1.96 | **2.15–2.32** |

Iberia's ratio is **1.23× higher** year-round and peaks in August (2.32),
directly confirming Saharan dust as a distinct pollution source in the
Iberian Peninsula.

---

## Data Sources

This project uses two public datasets, both free and openly licensed.

### 1. EEA Air Quality In-Situ Measurement Station Data

**What it is:** Ground-level measurements of NO₂, O₃, PM10, PM2.5, and SO₂
from official European monitoring stations.

| Property | Value |
|----------|-------|
| Source | European Environment Agency, via Zenodo |
| URL | [zenodo.org/records/17085064](https://zenodo.org/records/17085064) |
| Version | v3 |
| Coverage | 2015–2023, pan-European |
| Format | Parquet (annual, monthly, and hourly aggregates) |
| Volume used | ~25,000 station-years (annual) and ~309,000 station-months (monthly) |

**Why this source:** It provides **consistent, quality-controlled** measurements
with documented **coverage metadata** (`cov.year.PM2.5`), allowing us to
exclude stations with incomplete records. The dataset is a benchmark used
in published air-quality research.

**Filtering applied:**
- Restricted to four focus countries: **ES, PT, FR, DE**
- Restricted to **mainland Europe** (lat 35–60°N, lon −10 to 30°E) to
  exclude climatologically distinct overseas territories (Canary Islands,
  Azores, Caribbean, Réunion)
- Required **≥ 75% data coverage** for PM2.5 (standard for a valid annual mean)

**Final analysis set:** 686 stations × 108 months = **42,697 station-months**

### 2. ERA5 Reanalysis Weather Data

**What it is:** A **global atmospheric reanalysis** product — the ECMWF's
best-estimate reconstruction of past weather using a physics-based model
combined with observations.

| Property | Value |
|----------|-------|
| Source | Copernicus Climate Data Store (ECMWF) |
| URL | [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu/) |
| Dataset | `reanalysis-era5-single-levels-monthly-means` |
| Coverage | 2015–2023, global, 0.25° × 0.25° grid |
| Variables used | 2m temperature, 2m dewpoint, 10m u/v wind, surface pressure, total precipitation |

**Why this source:** Unlike station-based weather data (which is spatially
sparse), ERA5 provides **weather values at any coordinate on Earth**, so
every PM2.5 station receives a physically consistent weather estimate —
even remote sites.

**Interpolation method:** Linear interpolation from the ERA5 grid to each
station's exact coordinates, producing monthly values for all 686 stations.

**Why not Open-Meteo?** An initial attempt using [Open-Meteo](https://open-meteo.com/)
station data proved insufficient: median distance from a PM2.5 station to
its nearest weather station was **92 km**, with 45% of stations over 100 km.
ERA5 eliminates this problem entirely.

---

## Project Architecture

This project combines **Case Study 1 (Data Science)** and **Case Study 2
(Data Analytics)** into a single end-to-end pipeline. Both tracks share the
same data layer and tell one coherent story.

```text
┌─────────────────────────────────────────────────────────────┐
│  BUSINESS PROBLEM                                           │
│  "What drives PM2.5 variation across Europe, and can we     │
│   predict future pollution from weather + station data?"    │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  DATA LAYER (MySQL)                                         │
│  • Raw EEA Parquet → cleaned CSV → MySQL tables             │
│  • ERA5 NetCDF → interpolated → MySQL table                 │
│  • SQL for filtering, joins, aggregations                   │
│  • Python for deeper wrangling + interpolation              │
└─────────────────────────────────────────────────────────────┘
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
┌──────────────────────────┐   ┌──────────────────────────┐
│  TRACK A: ANALYTICS      │   │  TRACK B: DATA SCIENCE   │
│  (Case Study 2)          │   │  (Case Study 1)          │
│                          │   │                          │
│  • SQL analysis          │   │  • Feature engineering   │
│  • KPIs & metrics        │   │  • 4 models compared     │
│  • Tableau dashboard     │   │  • Hyperparameter tuning │
│  • Business insights     │   │  • Evaluation metrics    │
└──────────────────────────┘   └──────────────────────────┘
              │                           │
              └─────────────┬─────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  PRESENTATION (one story, two acts)                         │
│  Act 1: "What is happening?" (dashboard + insights)         │
│  Act 2: "What will happen?" (model predictions)             │
└─────────────────────────────────────────────────────────────┘
```

### The Pipeline in Five Stages

**1. Data Acquisition**
- Download EEA Parquet files from Zenodo
- Download ERA5 NetCDF from Copernicus CDS
- Export to CSVs with NULL-aware encoding

**2. Data Loading & Cleaning (SQL)**
- Load raw tables into MySQL
- Handle blanks vs NULLs correctly
- Apply coverage filters (≥75%)
- Restrict to mainland Europe

**3. Transformation & Joining (SQL)**
- Build annual and monthly analysis views
- Consistent station universe between annual and monthly
- Join ERA5 weather to PM2.5 measurements

**4. Analysis & Modeling (Python)**
- Exploratory data analysis (EDA) with statistical tests
- Feature engineering (cyclical encoding, one-hot, scaling)
- Train/test split by time (2015–2021 / 2022–2023)
- Train 4 models, tune the best, evaluate

**5. Communication (Tableau + Slides)**
- Interactive dashboard for stakeholders
- Presentation telling the analytical story

---

## Repository Structure

```text
Final Project/
├── README.md                       This file
├── Architecture.md                 Original project plan (kept for reference)
├── requirements.txt                Python dependencies
├── .env                            MySQL credentials (not tracked)
├── .gitignore                      Ignored files
│
├── data/                           Data (not tracked — regenerable)
│   ├── README.md                   Data source documentation
│   ├── raw/                        Source files
│   │   ├── annual.parquet          EEA annual aggregates
│   │   ├── monthly.parquet         EEA monthly aggregates
│   │   ├── era5_meteo.nc           ERA5 meteo (temp, wind, pressure)
│   │   └── era5_precip.nc          ERA5 precipitation
│   └── processed/                  Intermediate CSVs
│       ├── annual_raw.csv          For MySQL load
│       ├── monthly_raw.csv         For MySQL load
│       └── weather_era5.csv        Interpolated weather at stations
│
├── sql/                            SQL pipeline (run in order)
│   ├── 01_create_schema.sql        Annual table
│   ├── 02_load_data.sql            Annual load
│   ├── 03_analysis_layer.sql       Annual analysis view
│   ├── 04_create_schema_monthly.sql Monthly table
│   ├── 05_load_monthly.sql         Monthly load
│   ├── 06_analysis_layer_monthly.sql Monthly analysis view
│   ├── 07_analysis_queries.sql     EDA queries
│   ├── 08_trend_analysis.sql       Year-over-year trend
│   ├── 09_dust_signature.sql       PM10/PM2.5 ratio analysis
│   ├── 10_create_weather_table.sql Weather table
│   ├── 11_load_weather.sql         Weather load
│   └── 12_combined_view.sql        Combined PM2.5 + weather view
│
├── src/                            Python utilities
│   ├── __init__.py                 Package marker
│   ├── db.py                       MySQL connection
│   ├── export_to_csv.py            Parquet → CSV (NULL-safe)
│   ├── fetch_era5.py               Download ERA5 from CDS
│   ├── era5_inspect.py             NetCDF structure check
│   ├── era5_to_stations.py         Grid → station interpolation
│   ├── fetch_weather.py            Open-Meteo attempt (documented iteration)
│   └── check_weather_coverage.py   Coverage validation
│
├── notebooks/                      Analysis notebooks
│   ├── 01_data_loading_and_check.ipynb   Data inspection
│   ├── 02_eda_air_quality.ipynb          EDA + statistics
│   └── 03_modeling_pm25.ipynb            ML modeling
│
├── models/                         Model artifacts (not tracked)
│   ├── README.md                   Model documentation
│   └── xgb_pm25_with_weather.joblib Trained XGBoost pipeline
│
└── dashboard/                      Tableau dashboard (link only)
    └── README.md                   Dashboard documentation
```

## Model Performance

### Objective

Predict **monthly PM2.5 concentration** (µg/m³) using station metadata,
seasonal timing, geographic position, and ERA5 weather features.

### Validation Strategy

**Temporal train/test split** — train on 2015–2021, test on 2022–2023.

This is more honest than a random split because it mirrors the real use case:
predicting *future* pollution from *past* patterns. It also avoids the
optimistic bias that random splits introduce when data has temporal structure.

### Models Compared

| Model | Test RMSE | Test MAE | Test R² | Notes |
|-------|-----------|----------|---------|-------|
| Linear Regression | 3.359 | 2.509 | 0.175 | Baseline |
| Random Forest | 2.947 | 2.239 | 0.365 | Severe overfitting (train R² 0.973) |
| XGBoost (default) | 2.788 | 2.066 | 0.432 | Built-in shrinkage helps |
| **XGBoost (tuned)** | **2.664** | **1.983** | **0.481** | **Best model** |

### Impact of Weather Features

The single biggest improvement came from adding ERA5 weather data:

| Metric | Without weather | With weather | Change |
|--------|----------------|--------------|--------|
| Test R² | 0.210 | **0.481** | **+129%** |
| Test RMSE | 3.495 | **2.664** | −24% |
| Test MAE | 2.568 | **1.983** | −23% |

**Interpretation:** Weather variables — especially temperature — are more
important than station metadata for predicting monthly PM2.5. This confirms
that meteorological conditions, not just source location, drive pollution
variation.

### Top Predictors (Feature Importance)

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | **Temperature** | 0.125 |
| 2 | Station area (remote/rural) | 0.088 |
| 3 | Region (Iberia) | 0.082 |
| 4 | Year | 0.074 |
| 5 | Station area (urban) | 0.069 |
| 6 | Station type (traffic) | 0.062 |
| 7 | Station area (suburban) | 0.062 |
| 8–9 | Seasonality (month_sin + month_cos) | 0.118 combined |
| 10–15 | Precipitation, dewpoint, pressure, latitude, wind, longitude | ~0.22 combined |

**Weather features contribute ~29% of total predictive signal.**

### What Would Improve It Further

The model reaches **R² = 0.48** with the features available. Higher performance
would require data we don't have here:

- **Hourly meteorology** — daily temperature inversions drive daily spikes
- **Emission inventories** — actual traffic and industrial activity at each site
- **Satellite aerosol data** — MODIS or Sentinel-5P for spatially continuous PM2.5
- **Wildfire records** — major contributor to Iberian summer spikes
- **Local geography** — street canyons, valley topography, proximity to highways

This is documented as future work.

### Model Artifact

The tuned pipeline (preprocessing + XGBoost) is saved to:
models/xgb_pm25_with_weather.joblib

It can be loaded with `joblib.load()` and used to predict PM2.5 for any new
observation with the same feature schema.

---

## How to Reproduce

This project is fully reproducible from public data sources. Follow the steps
below to rebuild the pipeline, models, and dashboard from scratch.

### Prerequisites

- **Python 3.13+**
- **MySQL 8.0+** (server running locally)
- **VS Code** (recommended) or any Python IDE
- **Tableau Public account** (free) — optional, only for the dashboard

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

Enable `local_infile` (needed for `LOAD DATA LOCAL INFILE`). One-time setup:

```sql
SET GLOBAL local_infile = ON;
```

Or edit `/etc/mysql/mysql.conf.d/mysqld.cnf` and add `local_infile = 1` under
`[mysqld]`, then restart MySQL.

### Step 4 — Download Source Data

**EEA Air Quality Data:**

1. Visit [zenodo.org/records/17085064](https://zenodo.org/records/17085064)
2. Download `annual.parquet` and `monthly.parquet`
3. Place them in `data/raw/`

**ERA5 Weather Data:**

1. Register at [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu/)
2. Accept the ERA5 licence on the download page
3. Create `~/.cdsapirc` in your home directory with:
   ```
   url: https://cds.climate.copernicus.eu/api
   key: YOUR-PERSONAL-ACCESS-TOKEN
   ```

### Step 5 — Run the Pipeline

**Stage 1 — Export data to CSV:**

```bash
python -m src.export_to_csv
```

**Stage 2 — Build the SQL database:**

Open the MySQL client:

```bash
mysql --local-infile=1 -u aq_user -p air_quality
```

Then run the SQL scripts in order:

```sql
source sql/01_create_schema.sql;
source sql/02_load_data.sql;
source sql/03_analysis_layer.sql;
source sql/04_create_schema_monthly.sql;
source sql/05_load_monthly.sql;
source sql/06_analysis_layer_monthly.sql;
```

**Stage 3 — Fetch and load weather:**

```bash
python -m src.fetch_era5        # download ERA5 (5–20 min)
python -m src.era5_inspect      # verify structure
python -m src.era5_to_stations  # interpolate to stations
```

Then in MySQL:

```sql
source sql/10_create_weather_table.sql;
source sql/11_load_weather.sql;
source sql/12_combined_view.sql;
```

**Stage 4 — Run the notebooks:**

Open each notebook in VS Code or Jupyter and run all cells:

1. `notebooks/01_data_loading_and_check.ipynb`
2. `notebooks/02_eda_air_quality.ipynb`
3. `notebooks/03_modeling_pm25.ipynb` — this saves the trained model

### Step 6 — Reproducibility Notes

- **Random seeds are set** (`random_state=42`) in all modeling steps, so
  notebook outputs reproduce exactly.
- **All data is public and free.** No API keys or paid services are required
  beyond the free Copernicus registration.
- **The temporal split (2015–2021 train / 2022–2023 test)** ensures that
  model evaluation reflects real forecasting conditions, not overfitting.
- **The `data/` folder is not tracked in git.** All files are regenerable
  from source via the scripts above.

---

## Technologies Used

### Data & Storage

| Technology | Purpose |
|------------|---------|
| **MySQL 8.4** | Relational database — stores raw tables, analysis views, and combined data |
| **MySQL Workbench** | GUI for database exploration and query testing |
| **DuckDB** | Ad-hoc Parquet inspection during development |
| **Parquet** | Columnar storage format for source EEA data |
| **NetCDF** | Gridded format for ERA5 weather data |
| **CSV** | Intermediate format between Python and MySQL |

### Python Stack

| Package | Purpose |
|---------|---------|
| **pandas** | Tabular data manipulation |
| **numpy** | Numerical operations |
| **scipy** | Statistical tests (Mann-Whitney, Kruskal-Wallis, Shapiro-Wilk) |
| **sqlalchemy** | Database connection layer |
| **pymysql** | MySQL driver |
| **python-dotenv** | Load credentials from `.env` |
| **xarray** | Read and interpolate NetCDF (ERA5) |
| **netCDF4** | Underlying NetCDF backend |
| **cdsapi** | Copernicus CDS API client |
| **requests** | HTTP requests (Open-Meteo iteration) |
| **scikit-learn** | ML pipelines, preprocessing, model evaluation |
| **xgboost** | Gradient boosting model |
| **joblib** | Model persistence |
| **matplotlib** | Static plots |
| **seaborn** | Statistical visualizations |
| **jupyter** | Interactive notebook environment |

### SQL Techniques Used

- **Joins** — combining annual/monthly tables with weather data
- **CTEs (`WITH`)** — consistent-station subsetting, composition checks
- **Window functions** — ranking, partitioning by region
- **Aggregations** — `GROUP BY` with `AVG`, `COUNT`, `STDDEV`
- **Conditional logic** — `CASE WHEN` for region labeling
- **Views** — layered data transformations
- **`NULLIF`** — safe division in ratio computations
- **`LOAD DATA LOCAL INFILE`** — bulk CSV loading

### Machine Learning Techniques

- **Temporal train/test split** — prevents data leakage across time
- **ColumnTransformer pipeline** — mixed numeric/categorical preprocessing
- **StandardScaler** — feature standardization
- **OneHotEncoder** — categorical variable encoding (with `drop="first"`)
- **Cyclical encoding** — `sin`/`cos` transformation for month
- **Target leakage prevention** — excluding co-measured pollutants
- **Model comparison** — Linear Regression, Random Forest, XGBoost
- **Hyperparameter tuning** — `RandomizedSearchCV` with 5-fold CV
- **Evaluation metrics** — RMSE, MAE, R²
- **Feature importance** — gain-based interpretation

### Communication

| Tool | Purpose |
|------|---------|
| **Tableau Public** | Interactive dashboard (link above) |
| **Jupyter Notebooks** | Analytical narrative and reproducible code |
| **Markdown** | Project documentation |
| **Git & GitHub** | Version control and portfolio hosting |

---
## Author
| | |
|---|---|
| **Author** | Ana Preto |
| **Cohort** | Ironhack Data Analytics Bootcamp, 2026 |
| **GitHub** | [@AnaP2020](https://github.com/AnaP2020) |
| **Repository** | [Final_Project_-air_quality](https://github.com/AnaP2020/Final_Project_-air_quality) |

---

## Acknowledgements

- **European Environment Agency** — for providing open, quality-controlled
  air quality data via Zenodo.
- **ECMWF / Copernicus Climate Data Store** — for ERA5 reanalysis data,
  freely available under the Copernicus licence.
- **Open-Meteo** — for the free weather API used during the project's
  exploratory phase (later superseded by ERA5).
- **Ironhack instructors and cohort** — for the structure, feedback, and
  support throughout the bootcamp.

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

*Last updated: September 2026*