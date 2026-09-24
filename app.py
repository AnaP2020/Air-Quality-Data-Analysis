# app.py
# Purpose: Streamlit dashboard for PM2.5 analysis across Europe.
# Data: EEA Air Quality + ERA5 weather + boundary layer height.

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
    page_title="Air Quality Across Europe — 2015–2023",
    page_icon="🌍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🌍 Air Quality Across Europe")
st.markdown("**An End-to-End Analysis of PM2.5 — 14 countries, 7 regions, 2015–2023**")
st.markdown("---")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    engine = get_engine()
    with engine.connect() as conn:
        monthly = pd.read_sql("SELECT * FROM pm25_monthly_ext", conn)
        combined = pd.read_sql("SELECT * FROM pm25_with_weather_ext", conn)
    return monthly, combined

with st.spinner("Loading data..."):
    df_monthly, df_full = load_data()

# ---------------------------------------------------------------------------
# Area grouping
# ---------------------------------------------------------------------------
def group_area(area):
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
st.sidebar.markdown(f"**Regions:** {df['region'].nunique()}")
st.sidebar.markdown(f"**Countries:** {df['country'].nunique()}")

if len(df) == 0:
    st.warning("No data matches the current filters. Please adjust the sidebar selections.")
    st.stop()

# ---------------------------------------------------------------------------
# KPI Row
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)

overall_avg = df["pm25"].mean()
n_stations = df["station_id"].nunique()
n_countries = df["country"].nunique()

# Show cleanest and dirtiest regions
region_means = df.groupby("region")["pm25"].mean().sort_values()
cleanest = region_means.index[0]
dirtiest = region_means.index[-1]

col1.metric("Overall Average PM2.5", f"{overall_avg:.2f} µg/m³")
col2.metric(f"Cleanest: {cleanest}", f"{region_means.iloc[0]:.2f} µg/m³")
col3.metric(f"Dirtiest: {dirtiest}", f"{region_means.iloc[-1]:.2f} µg/m³")
col4.metric("Stations Analyzed", f"{n_stations}")

st.markdown("---")

# ---------------------------------------------------------------------------
# Scenario comparison
# ---------------------------------------------------------------------------
st.subheader("🔍 Compare Two Scenarios")
st.markdown("*Adjust two scenarios side-by-side to see how the model estimates PM2.5.*")

@st.cache_resource
def load_model():
    return joblib.load("models/xgb_pm25_with_weather.joblib")

model = load_model()

# Region-specific defaults (including BLH)
region_config = {
    "Iberia": {
        "lat": 40.0, "lon": -4.0, "dew": 6.0, "wind": 2.0,
        "press": 970.0, "precip": 30.0, "blh": 520.0,
        "temps": {"Cold": 5.0, "Typical": 15.0, "Warm": 28.0},
    },
    "Central Europe": {
        "lat": 50.0, "lon": 10.0, "dew": 3.0, "wind": 2.0,
        "press": 990.0, "precip": 50.0, "blh": 555.0,
        "temps": {"Cold": -5.0, "Typical": 8.0, "Warm": 22.0},
    },
    "Western Europe": {
    "lat": 51.5, "lon": 3.0, "dew": 5.0, "wind": 3.0,
    "press": 1005.0, "precip": 65.0, "blh": 510.0,
    "temps": {"Cold": 2.0, "Typical": 10.0, "Warm": 20.0},
},
    "Southern Europe": {
        "lat": 45.0, "lon": 10.0, "dew": 6.0, "wind": 1.5,
        "press": 985.0, "precip": 60.0, "blh": 440.0,
        "temps": {"Cold": 2.0, "Typical": 14.0, "Warm": 28.0},
    },
    "Eastern Europe": {
        "lat": 52.0, "lon": 20.0, "dew": 2.0, "wind": 2.5,
        "press": 995.0, "precip": 40.0, "blh": 570.0,
        "temps": {"Cold": -8.0, "Typical": 7.0, "Warm": 22.0},
    },
    "Nordics": {
        "lat": 60.0, "lon": 15.0, "dew": 0.0, "wind": 2.5,
        "press": 1000.0, "precip": 55.0, "blh": 560.0,
        "temps": {"Cold": -15.0, "Typical": 3.0, "Warm": 18.0},
    },
    "Southeastern Europe": {
        "lat": 39.0, "lon": 35.0, "dew": 4.0, "wind": 2.0,
        "press": 920.0, "precip": 35.0, "blh": 590.0,
        "temps": {"Cold": -3.0, "Typical": 12.0, "Warm": 28.0},
    },
}

area_lookup = {
    "background": "rural",
    "industrial": "urban",
    "traffic": "urban",
}

def predict_scenario(region, station_type, month, temp_level):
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
        "blh_mean": cfg["blh"],
        "region": region,
        "station_type": station_type,
        "station_area": station_area,
    }])
    return float(model.predict(input_df)[0])


col_a, col_b = st.columns(2)

with col_a:
    st.markdown("##### Scenario A")
    a_region = st.selectbox("Region", list(region_config.keys()), key="a_region")
    a_stype = st.selectbox("Station type", ["background", "industrial", "traffic"], key="a_stype")
    a_month = st.slider("Month", 1, 12, 1, key="a_month")
    a_temp = st.selectbox("Temperature level", ["Cold", "Typical", "Warm"], index=0, key="a_temp")

with col_b:
    st.markdown("##### Scenario B")
    b_region = st.selectbox("Region", list(region_config.keys()), key="b_region", index=0)
    b_stype = st.selectbox("Station type", ["background", "industrial", "traffic"], key="b_stype", index=0)
    b_month = st.slider("Month", 1, 12, 7, key="b_month")
    b_temp = st.selectbox("Temperature level", ["Cold", "Typical", "Warm"], index=2, key="b_temp")

pred_a = predict_scenario(a_region, a_stype, a_month, a_temp)
pred_b = predict_scenario(b_region, b_stype, b_month, b_temp)

st.markdown("---")

col_ma, col_mb, col_diff = st.columns(3)

with col_ma:
    st.metric("Scenario A Estimate", f"{pred_a:.1f} µg/m³")

with col_mb:
    st.metric("Scenario B Estimate", f"{pred_b:.1f} µg/m³")

with col_diff:
    diff = pred_b - pred_a
    diff_pct = (diff / pred_a) * 100 if pred_a > 0 else 0
    st.metric("Difference (B − A)", f"{diff:+.1f} µg/m³", f"{diff_pct:+.0f}%")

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

st.markdown("---")

# ---------------------------------------------------------------------------
# Seasonal curve
# ---------------------------------------------------------------------------
st.subheader("Seasonal Pattern by Region")

seasonal = df.groupby(["region", "month"])["pm25"].mean().reset_index()
seasonal.columns = ["Region", "Month", "PM2.5"]

region_colors = {
    "Iberia":              "#ff7f0e",  # orange
    "Central Europe":      "#1f77b4",  # blue
    "Western Europe":      "#9467bd",  # purple
    "Southern Europe":     "#17becf",  # cyan
    "Eastern Europe":      "#d62728",  # red
    "Nordics":             "#2ca02c",  # green
    "Southeastern Europe": "#8c564b",  # brown
}

fig = px.line(
    seasonal,
    x="Month",
    y="PM2.5",
    color="Region",
    markers=True,
    title="Average Monthly PM2.5",
    labels={"PM2.5": "PM2.5 (µg/m³)"},
    color_discrete_map=region_colors,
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
    zoom=3,
    center={"lat": 50, "lon": 10},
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
The contrast across Europe is visually immediate: green Nordics, yellow
Iberia, orange Central Europe, red Eastern and Southeastern Europe.*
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
    color_discrete_map=region_colors,
)
fig_trend.update_layout(height=400)
fig_trend.update_xaxes(dtick=1)

st.plotly_chart(fig_trend, width="stretch")

st.markdown("""
*Both clean and polluted regions show improvement since 2015. The 2020 dip
reflects COVID-19 lockdowns; the 2022 rebound aligns with post-pandemic
recovery and the European energy crisis.*
""")
st.caption(
    "📊 Data availability note: Southeastern Europe (Turkey) reports through "
    "2022 only — 2023 data has not been published. Within Western Europe, the "
    "UK has gaps in 2020–2023 (post-Brexit reporting changes), but Belgium and "
    "the Netherlands provide continuous coverage, so the regional trend line "
    "remains complete. All other regions have full 2015–2023 coverage."
)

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
    color_discrete_map=region_colors,
)
fig_stype.update_layout(height=450)

st.plotly_chart(fig_stype, width="stretch")

st.markdown("""
*Traffic is highest in most regions — but the **regional gap overwhelms
the source-type gap**. Turkey's background stations exceed every other
region's traffic stations. "Where you are" matters more than "what kind
of station you are."*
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
    {"Model": "Linear Regression",  "Test R²": 0.506, "RMSE": 4.142},
    {"Model": "Random Forest",      "Test R²": 0.554, "RMSE": 3.935},
    {"Model": "XGBoost (default)",  "Test R²": 0.614, "RMSE": 3.661},
    {"Model": "XGBoost (tuned)",    "Test R²": 0.645, "RMSE": 3.514},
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
        {"Feature": "region_Nordics",              "Importance": 0.284},
        {"Feature": "region_Eastern Europe",       "Importance": 0.171},
        {"Feature": "region_Southeastern Europe",  "Importance": 0.102},
        {"Feature": "region_Iberia",               "Importance": 0.079},
        {"Feature": "region_Southern Europe",      "Importance": 0.052},
        {"Feature": "temp_mean",                   "Importance": 0.045},
        {"Feature": "longitude",                   "Importance": 0.041},
        {"Feature": "latitude",                    "Importance": 0.029},
        {"Feature": "month_cos",                   "Importance": 0.027},
        {"Feature": "blh_mean",                    "Importance": 0.018},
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
*Adding ERA5 weather features, boundary layer height, and 6 additional
countries **tripled** the model's explanatory power (R² 0.21 → 0.645).
The top three regions — Nordics, Eastern Europe, and Southeastern Europe —
anchor the model's understanding of European pollution regimes.*
""")

# ---------------------------------------------------------------------------
# Dust signature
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
        color_discrete_map=region_colors,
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
    st.caption(
    "Note: The Nordic spring spike (April) reflects road dust — studded tires "
    "and winter sand release coarse PM10 when snow melts. This is a "
    "well-documented Nordic phenomenon, not a data error."
)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption("Built with Streamlit · Data: EEA + ERA5 · Model: XGBoost (R² = 0.645)")