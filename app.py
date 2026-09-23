# app.py
# Purpose: Streamlit dashboard for PM2.5 analysis across Iberia and Central Europe.
# Data: EEA Air Quality + ERA5 weather (via MySQL views pm25_monthly and pm25_with_weather).

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import numpy as np
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px

from src.db import get_engine

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PM2.5 Air Quality — Europe 2015–2023",
    page_icon="🌍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🌍 PM2.5 Air Quality in Europe")
st.markdown("**Mainland Portugal, Spain, France, and Germany — 2015 to 2023**")
st.markdown("---")

# ---------------------------------------------------------------------------
# Load data — two views
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    engine = get_engine()
    with engine.connect() as conn:
        monthly = pd.read_sql("SELECT * FROM pm25_monthly", conn)
        combined = pd.read_sql("SELECT * FROM pm25_with_weather", conn)
    return monthly, combined

with st.spinner("Loading data..."):
    df_monthly, df_full = load_data()

# ---------------------------------------------------------------------------
# Area grouping — collapse 6 categories into 3
# ---------------------------------------------------------------------------
def group_area(area):
    """Collapse detailed station areas into 3 broad categories."""
    if area == "urban":
        return "urban"
    if area == "suburban":
        return "suburban"
    return "rural"

df_full["area_group"] = df_full["station_area"].apply(group_area)
df_monthly["area_group"] = df_monthly["station_area"].apply(group_area)

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("🔍 Filters")

regions_available = sorted(df_full["region"].dropna().unique())
region_choice = st.sidebar.multiselect(
    "Region",
    options=regions_available,
    default=regions_available,
)

year_min = int(df_full["year"].min())
year_max = int(df_full["year"].max())
year_range = st.sidebar.slider(
    "Year range",
    min_value=year_min,
    max_value=year_max,
    value=(year_min, year_max),
)

stype_available = sorted(df_full["station_type"].dropna().unique())
stype_choice = st.sidebar.multiselect(
    "Station type",
    options=stype_available,
    default=stype_available,
)

area_available = ["urban", "suburban", "rural"]
area_choice = st.sidebar.multiselect(
    "Station area",
    options=area_available,
    default=area_available,
)

df = df_full[
    (df_full["region"].isin(region_choice))
    & (df_full["year"].between(year_range[0], year_range[1]))
    & (df_full["station_type"].isin(stype_choice))
    & (df_full["area_group"].isin(area_choice))
].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Filtered data:** {len(df):,} rows")
st.sidebar.markdown(f"**Stations:** {df['station_id'].nunique()}")

if len(df) == 0:
    st.warning("No data matches the current filters. Please adjust the sidebar selections.")
    st.stop()

# ---------------------------------------------------------------------------
# KPI Row
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

overall_avg = df["pm25"].mean()
n_stations = df["station_id"].nunique()
n_obs = len(df)

if len(region_choice) == 2:
    ce_avg = df[df["region"] == "Central Europe"]["pm25"].mean()
    ib_avg = df[df["region"] == "Iberia"]["pm25"].mean()
    col1.metric("Overall Average PM2.5", f"{overall_avg:.2f} µg/m³")
    col2.metric("Central Europe", f"{ce_avg:.2f} µg/m³", f"+{ce_avg - ib_avg:.2f}")
    col3.metric("Iberia", f"{ib_avg:.2f} µg/m³")
    col4.metric("Stations Analyzed", f"{n_stations}")
else:
    region_name = region_choice[0] if region_choice else "—"
    col1.metric("Overall Average PM2.5", f"{overall_avg:.2f} µg/m³")
    col2.metric(f"{region_name} Avg", f"{overall_avg:.2f} µg/m³")
    col3.metric("Observations", f"{n_obs:,}")
    col4.metric("Stations Analyzed", f"{n_stations}")

st.markdown("---")

# ---------------------------------------------------------------------------
# Scenario comparison tool
# ---------------------------------------------------------------------------
st.subheader("🔍 Compare Two Scenarios")
st.markdown("*Adjust two scenarios side-by-side to see how the model estimates PM2.5 differently.*")

@st.cache_resource
def load_model():
    return joblib.load("models/xgb_pm25_with_weather.joblib")

model = load_model()

# Region-based defaults and temperature options
region_config = {
    "Central Europe": {
        "lat": 50.0, "lon": 10.0, "dew": 3.0, "wind": 2.0,
        "press": 990.0, "precip": 50.0,
        "temps": {"Cold": -5.0, "Typical": 8.0, "Warm": 22.0},
    },
    "Iberia": {
        "lat": 40.0, "lon": -4.0, "dew": 6.0, "wind": 2.0,
        "press": 970.0, "precip": 30.0,
        "temps": {"Cold": 5.0, "Typical": 15.0, "Warm": 28.0},
    },
}

area_lookup = {
    "background": "rural",
    "industrial": "urban",
    "traffic": "urban",
}

def predict_scenario(region, station_type, month, temp_level):
    """Build the feature row and predict PM2.5 for one scenario."""
    cfg = region_config[region]
    temp = cfg["temps"][temp_level]
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    station_area = area_lookup[station_type]

    input_df = pd.DataFrame([{
        "year": 2023,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "latitude": cfg["lat"],
        "longitude": cfg["lon"],
        "temp_mean": temp,
        "dewpoint_mean": cfg["dew"],
        "wind_mean": cfg["wind"],
        "pressure_mean": cfg["press"],
        "precip_sum": cfg["precip"],
        "region": region,
        "station_type": station_type,
        "station_area": station_area,
    }])
    return float(model.predict(input_df)[0])


col_a, col_b = st.columns(2)

with col_a:
    st.markdown("##### Scenario A")
    a_region = st.selectbox("Region", ["Central Europe", "Iberia"], key="a_region")
    a_stype = st.selectbox("Station type", ["background", "industrial", "traffic"], key="a_stype")
    a_month = st.slider("Month", 1, 12, 1, key="a_month")
    a_temp = st.selectbox("Temperature level", ["Cold", "Typical", "Warm"], index=0, key="a_temp")

with col_b:
    st.markdown("##### Scenario B")
    b_region = st.selectbox("Region", ["Central Europe", "Iberia"], key="b_region", index=0)
    b_stype = st.selectbox("Station type", ["background", "industrial", "traffic"], key="b_stype", index=0)
    b_month = st.slider("Month", 1, 12, 7, key="b_month")
    b_temp = st.selectbox("Temperature level", ["Cold", "Typical", "Warm"], index=2, key="b_temp")

# Compute both predictions
pred_a = predict_scenario(a_region, a_stype, a_month, a_temp)
pred_b = predict_scenario(b_region, b_stype, b_month, b_temp)

st.markdown("---")

# Show side-by-side metrics
col_ma, col_mb, col_diff = st.columns(3)

with col_ma:
    st.metric("Scenario A Estimate", f"{pred_a:.1f} µg/m³")

with col_mb:
    st.metric("Scenario B Estimate", f"{pred_b:.1f} µg/m³")

with col_diff:
    diff = pred_b - pred_a
    diff_pct = (diff / pred_a) * 100 if pred_a > 0 else 0
    st.metric("Difference (B − A)", f"{diff:+.1f} µg/m³", f"{diff_pct:+.0f}%")

# Narrative interpretation
if abs(diff) < 0.5:
    st.info("The model estimates these two scenarios to be similar in PM2.5.")
else:
    higher = "B" if diff > 0 else "A"
    pct = abs(diff_pct)
    st.info(
        f"The model estimates Scenario **{higher}** to be **{pct:.0f}%** higher "
        f"in PM2.5 than the other scenario."
    )

st.caption(
    "⚠️ This is an exploratory tool. It shows the model's learned relationships, "
    "not real-time forecasts. Scenarios are constrained to typical weather for "
    "each region to avoid extrapolating beyond the training data."
)
# ---------------------------------------------------------------------------
# Seasonal curve
# ---------------------------------------------------------------------------
st.subheader("Seasonal Pattern by Region")

seasonal = df.groupby(["region", "month"])["pm25"].mean().reset_index()
seasonal.columns = ["Region", "Month", "PM2.5"]

fig = px.line(
    seasonal,
    x="Month",
    y="PM2.5",
    color="Region",
    markers=True,
    title="Average Monthly PM2.5",
    labels={"PM2.5": "PM2.5 (µg/m³)"},
)
fig.update_layout(height=400)
fig.update_xaxes(dtick=1)

st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Station map
# ---------------------------------------------------------------------------
st.subheader("Monitoring Station Network")

station_avg = (df
    .groupby(["station_id", "region", "latitude", "longitude"])
    .agg(avg_pm25=("pm25", "mean"), n_obs=("pm25", "count"))
    .reset_index()
)

fig_map = px.scatter_map(
    station_avg,
    lat="latitude",
    lon="longitude",
    color="avg_pm25",
    size="avg_pm25",
    hover_name="station_id",
    hover_data={"region": True, "avg_pm25": ":.2f",
                "latitude": False, "longitude": False},
    color_continuous_scale="RdYlGn_r",
    size_max=12,
    zoom=4,
    center={"lat": 45, "lon": 5},
    map_style="carto-positron",
    labels={"avg_pm25": "Avg PM2.5 (µg/m³)"},
    height=600,
    opacity=0.75,
)
fig_map.update_coloraxes(cmin=5, cmax=18)
fig_map.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})

st.plotly_chart(fig_map, width="stretch")

st.markdown("""
*Each dot represents one monitoring station. **Color and size both reflect
average PM2.5** — redder and larger dots indicate more polluted locations.
The contrast between Iberia (mostly green/yellow) and Central Europe (orange/red)
is visually immediate.*
""")

# ---------------------------------------------------------------------------
# Yearly trend
# ---------------------------------------------------------------------------
st.subheader("How PM2.5 Has Changed Over Time")

yearly = df.groupby(["region", "year"])["pm25"].mean().reset_index()
yearly.columns = ["Region", "Year", "PM2.5"]

fig_trend = px.line(
    yearly,
    x="Year",
    y="PM2.5",
    color="Region",
    markers=True,
    title="Annual Average PM2.5",
    labels={"PM2.5": "PM2.5 (µg/m³)"},
)
fig_trend.update_layout(height=400)
fig_trend.update_xaxes(dtick=1)

st.plotly_chart(fig_trend, width="stretch")

st.markdown("""
*Both regions have improved since 2015 — Central Europe by ~34%, Iberia by ~16%
(using consistent stations). The 2020 dip reflects COVID-19 lockdowns;
the 2022 rebound aligns with post-pandemic recovery and the European energy crisis.*
""")

# ---------------------------------------------------------------------------
# Station type breakdown
# ---------------------------------------------------------------------------
st.subheader("Sources: Traffic, Industry, Background")

stype = df.groupby(["region", "station_type"])["pm25"].mean().reset_index()
stype.columns = ["Region", "Station Type", "PM2.5"]

fig_stype = px.bar(
    stype,
    x="Station Type",
    y="PM2.5",
    color="Region",
    barmode="group",
    title="Average PM2.5 by Station Type",
    labels={"PM2.5": "PM2.5 (µg/m³)"},
    text_auto=".1f",
)
fig_stype.update_layout(height=400)

st.plotly_chart(fig_stype, width="stretch")

st.markdown("""
*Traffic stations show the highest PM2.5 in both regions — road transport is
a universal local problem. But **Central Europe's background stations (10.2)
exceed Iberia's industrial stations (8.8)** — the regional baseline dominates
the local source type.*
""")

# ---------------------------------------------------------------------------
# Model results
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Predicting PM2.5 with Machine Learning")

col_a, col_b = st.columns(2)

with col_a:
    st.markdown("##### Model Comparison")
    model_df = pd.DataFrame([
        {"Model": "Linear Regression",  "Test R²": 0.175, "RMSE": 3.359},
        {"Model": "Random Forest",      "Test R²": 0.365, "RMSE": 2.947},
        {"Model": "XGBoost (default)",  "Test R²": 0.432, "RMSE": 2.788},
        {"Model": "XGBoost (tuned)",    "Test R²": 0.481, "RMSE": 2.664},
    ])

    fig_models = px.bar(
        model_df,
        x="Model",
        y="Test R²",
        text_auto=".3f",
        title="Test R² by Model",
    )
    fig_models.update_traces(marker_color="steelblue")
    fig_models.update_layout(height=350, showlegend=False)
    fig_models.update_xaxes(tickangle=-30)
    st.plotly_chart(fig_models, width="stretch")

with col_b:
    st.markdown("##### Top Predictors")
    importance_df = pd.DataFrame([
        {"Feature": "Temperature",       "Importance": 0.125},
        {"Feature": "Rural-remote area", "Importance": 0.088},
        {"Feature": "Iberia region",     "Importance": 0.082},
        {"Feature": "Year",              "Importance": 0.074},
        {"Feature": "Urban area",        "Importance": 0.069},
        {"Feature": "Traffic station",   "Importance": 0.062},
        {"Feature": "Suburban area",     "Importance": 0.062},
        {"Feature": "Season (cos)",      "Importance": 0.059},
        {"Feature": "Season (sin)",      "Importance": 0.059},
        {"Feature": "Precipitation",     "Importance": 0.046},
    ])

    fig_imp = px.bar(
        importance_df.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 10 Feature Importances",
    )
    fig_imp.update_traces(marker_color="seagreen")
    fig_imp.update_layout(height=350, showlegend=False)
    st.plotly_chart(fig_imp, width="stretch")

st.markdown("""
*Adding ERA5 weather features **more than doubled** the model's explanatory
power (R² 0.21 → 0.48). Temperature alone is the single most important
predictor — meteorological conditions, not just source location, drive
PM2.5 variation.*
""")

# ---------------------------------------------------------------------------
# Dust signature — filter-responsive
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("The Dust Fingerprint")

df_monthly_filtered = df_monthly[
    (df_monthly["region"].isin(region_choice))
    & (df_monthly["year"].between(year_range[0], year_range[1]))
    & (df_monthly["station_type"].isin(stype_choice))
    & (df_monthly["area_group"].isin(area_choice))
].copy()

dust = (df_monthly_filtered
    .dropna(subset=["pm10", "pm25"])
    .assign(ratio=lambda x: x["pm10"] / x["pm25"].replace(0, float("nan")))
    .groupby(["region", "month"], as_index=False)["ratio"]
    .mean()
)
dust.columns = ["Region", "Month", "PM10/PM2.5 Ratio"]

if len(dust) == 0:
    st.info("No dust-ratio data available for the current filters.")
else:
    fig_dust = px.line(
        dust,
        x="Month",
        y="PM10/PM2.5 Ratio",
        color="Region",
        markers=True,
        title="PM10/PM2.5 Ratio — Fingerprint of Pollution Source",
    )
    fig_dust.add_hline(
        y=2.0, line_dash="dash", line_color="gray",
        annotation_text="Dust threshold (>2.0)",
        annotation_position="bottom right",
    )
    fig_dust.update_layout(height=400)
    fig_dust.update_xaxes(dtick=1)

    st.plotly_chart(fig_dust, width="stretch")

    st.markdown("""
    *The PM10/PM2.5 ratio distinguishes mineral dust (>2.0) from anthropogenic
    sources (~1.0–1.5). **Iberia's ratio is consistently higher year-round and
    peaks in summer** — direct evidence of Saharan dust transport.*
    """)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption("Built with Streamlit · Data: EEA + ERA5 · Model: XGBoost (R² = 0.48)")