# app.py
# Purpose: Air Quality Across Europe — presentation mode + explorer mode.
# Presentation is the default. Explorer preserves the full interactive dashboard.

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import numpy as np
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.neighbors import NearestNeighbors
import plotly.graph_objects as go

from src.db import get_engine

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Air Quality Across Europe",
    page_icon="🌍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Data + model loading (cached once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    engine = get_engine()
    with engine.connect() as conn:
        monthly = pd.read_sql("SELECT * FROM pm25_monthly_ext", conn)
        combined = pd.read_sql("SELECT * FROM pm25_with_weather_ext", conn)
    return monthly, combined

@st.cache_resource
def load_model():
    return joblib.load("models/xgb_pm25_with_weather.joblib")

with st.spinner("Loading data..."):
    df_monthly, df_full = load_data()
    model = load_model()

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def group_area(area):
    if area == "urban":
        return "urban"
    if area == "suburban":
        return "suburban"
    return "rural"

df_full["area_group"] = df_full["station_area"].apply(group_area)
df_monthly["area_group"] = df_monthly["station_area"].apply(group_area)

region_colors = {
    "Iberia":              "#ff7f0e",
    "Central Europe":      "#1f77b4",
    "Western Europe":      "#9467bd",
    "Southern Europe":     "#17becf",
    "Eastern Europe":      "#d62728",
    "Nordics":             "#2ca02c",
    "Southeastern Europe": "#8c564b",
    "Western Balkans":     "#e377c2",
}

major_cities = pd.DataFrame([
    ("Lisbon",         38.7223, -9.1393),
    ("Porto",          41.1579, -8.6291),
    ("Madrid",         40.4168, -3.7038),
    ("Barcelona",      41.3874,  2.1686),
    ("Valencia",       39.4699, -0.3763),
    ("Seville",        37.3891, -5.9845),
    ("Paris",          48.8566,  2.3522),
    ("Lyon",           45.7640,  4.8357),
    ("Marseille",      43.2965,  5.3698),
    ("Berlin",         52.5200, 13.4050),
    ("Munich",         48.1351, 11.5820),
    ("Hamburg",        53.5511,  9.9937),
    ("Frankfurt",      50.1109,  8.6821),
    ("Prague",         50.0755, 14.4378),
    ("Vienna",         48.2082, 16.3738),
    ("Bratislava",     48.1486, 17.1077),
    ("London",         51.5074, -0.1278),
    ("Manchester",     53.4808, -2.2426),
    ("Birmingham",     52.4862, -1.8904),
    ("Brussels",       50.8503,  4.3517),
    ("Antwerp",        51.2194,  4.4025),
    ("Amsterdam",      52.3676,  4.9041),
    ("Rotterdam",      51.9244,  4.4777),
    ("Rome",           41.9028, 12.4964),
    ("Milan",          45.4642,  9.1900),
    ("Naples",         40.8518, 14.2681),
    ("Turin",          45.0703,  7.6869),
    ("Athens",         37.9838, 23.7275),
    ("Thessaloniki",   40.6401, 22.9444),
    ("Warsaw",         52.2297, 21.0122),
    ("Krakow",         50.0647, 19.9450),
    ("Bucharest",      44.4268, 26.1025),
    ("Stockholm",      59.3293, 18.0686),
    ("Gothenburg",     57.7089, 11.9746),
    ("Helsinki",       60.1699, 24.9384),
    ("Oslo",           59.9139, 10.7522),
    ("Istanbul",       41.0082, 28.9784),
    ("Ankara",         39.9334, 32.8597),
    ("Izmir",          38.4237, 27.1428),
    ("Sarajevo",       43.8563, 18.4131),
    ("Skopje",         41.9981, 21.4254),
    ("Belgrade",       44.7866, 20.4489),
    ("Pristina",       42.6629, 21.1655),
], columns=["city", "lat", "lon"])

@st.cache_data
def compute_city_summary(_df):
    station_meta = _df[["station_id", "latitude", "longitude"]].drop_duplicates()
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(major_cities[["lat", "lon"]].values)
    distances, indices = nn.kneighbors(station_meta[["latitude", "longitude"]].values)
    station_meta["city"] = major_cities.iloc[indices.flatten()]["city"].values
    station_meta["distance_km"] = distances.flatten() * 111

    df_city = _df.merge(station_meta[["station_id", "city", "distance_km"]],
                        on="station_id", how="left")
    city_counts = (df_city[df_city["distance_km"] <= 50]
        .groupby("city")["station_id"].nunique())
    valid = city_counts[city_counts >= 3].index
    df_city = df_city[(df_city["city"].isin(valid)) & (df_city["distance_km"] <= 50)]

    city_summary = (df_city.groupby("city")["pm25"]
        .agg(mean="mean", n="count")
        .round(2)
        .reset_index()
        .sort_values("mean", ascending=False))
    return city_summary

city_summary = compute_city_summary(df_full)

# ---------------------------------------------------------------------------
# Region config for the scenario predictor
# ---------------------------------------------------------------------------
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
    "Western Balkans": {
        "lat": 44.0, "lon": 18.0, "dew": 3.0, "wind": 1.5,
        "press": 950.0, "precip": 60.0, "blh": 485.0,
        "temps": {"Cold": -5.0, "Typical": 10.0, "Warm": 26.0},
    },
}

area_lookup = {"background": "rural", "industrial": "urban", "traffic": "urban"}

def predict_scenario(region, station_type, month, temp_level):
    cfg = region_config[region]
    temp = cfg["temps"][temp_level]
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    station_area = area_lookup[station_type]
    input_df = pd.DataFrame([{
        "year": 2023,
        "month_sin": month_sin, "month_cos": month_cos,
        "latitude": cfg["lat"], "longitude": cfg["lon"],
        "temp_mean": temp, "dewpoint_mean": cfg["dew"],
        "wind_mean": cfg["wind"], "pressure_mean": cfg["press"],
        "precip_sum": cfg["precip"], "blh_mean": cfg["blh"],
        "region": region, "station_type": station_type,
        "station_area": station_area,
    }])
    return float(model.predict(input_df)[0])

def create_r2_gauge():
    """Semicircular gauge showing final model R² vs. baseline."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=0.710,
        number={
            "font": {"size": 64, "color": "#ffffff", "family": "Inter"},
            "valueformat": ".3f",
        },
        title={
            "text": "Final Model R²",
            "font": {"size": 16, "color": "#b0b0b0", "family": "Inter"},
        },
        gauge={
            # Hide ticks/labels — we only want the arc
            "axis": {
                "range": [0, 1],
                "tickwidth": 0,
                "tickcolor": "rgba(0,0,0,0)",
                "tickfont": {"color": "rgba(0,0,0,0)", "size": 1},
                "tickvals": [0, 0.21, 0.5, 0.710, 1.0],
                "ticktext": ["", "", "", "", ""],
            },
            # The needle / fill — your accent color
            "bar": {"color": "#17becf", "thickness": 0.18},
            # Transparent gauge interior
            "bgcolor": "rgba(255,255,255,0.04)",
            "borderwidth": 0,
            # Colored zones behind the needle
            "steps": [
                {"range": [0, 0.21],    "color": "rgba(214, 39, 40, 0.15)"},   # red — baseline
                {"range": [0.21, 0.5],  "color": "rgba(255, 193, 7, 0.12)"},   # amber — middle
                {"range": [0.5, 0.710], "color": "rgba(23, 190, 207, 0.18)"},  # cyan — final zone
                {"range": [0.710, 1.0], "color": "rgba(255, 255, 255, 0.03)"}, # empty upper
            ],
            # Thin white line at the final value
            "threshold": {
                "line": {"color": "#ffffff", "width": 3},
                "thickness": 0.85,
                "value": 0.710,
            },
        },
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ffffff", "family": "Inter"},
        height=340,
        margin=dict(l=20, r=20, t=70, b=10),
    )
    return fig

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "mode" not in st.session_state:
    st.session_state.mode = "presentation"
if "slide" not in st.session_state:
    st.session_state.slide = 1

# ===========================================================================
# SLIDE FUNCTIONS
# ===========================================================================

def slide_01_title():
    import base64
    from pathlib import Path

    map_path = Path("reports/europe_map.png")
    if map_path.exists():
        map_b64 = base64.b64encode(map_path.read_bytes()).decode()
        map_url = f"data:image/png;base64,{map_b64}"
    else:
        map_url = ""

    st.markdown(f"""
<style>
    .title-slide {{
        position: relative;
        padding: 110px 60px 90px 60px;
        text-align: center;
        font-family: 'Inter', 'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, sans-serif;
        /* --- full-bleed: same recipe as the working test --- */
        margin-left: calc(-50vw + 50%);
        margin-right: calc(-50vw + 50%);
        width: 100vw;
        border-radius: 0;
        /* ---------------------------------------------------- */
        overflow: hidden;
        background-image: url('{map_url}');
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-color: #0e1117;
    }}
    .title-slide::before {{
        content: '';
        position: absolute;
        inset: 0;
        background: rgba(14, 17, 23, 0.60);
        z-index: 0;
    }}
    .title-slide > * {{
        position: relative;
        z-index: 1;
    }}
    .title-slide .accent-bar {{
        width: 200px;
        height: 4px;
        margin: 0 auto 50px auto;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
    }}
    .title-slide h1 {{
        font-size: 3.6rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #ffffff;
        margin: 0 0 16px 0;
        line-height: 1.1;
        text-shadow: 0 2px 24px rgba(0,0,0,0.75);
    }}
    .title-slide h2 {{
        font-size: 1.4rem;
        font-weight: 400;
        color: #d0d0d0;
        margin: 0 0 70px 0;
        letter-spacing: 0.01em;
        text-shadow: 0 1px 12px rgba(0,0,0,0.75);
    }}
    .title-slide .author {{
        font-size: 1rem;
        color: #f0f0f0;
        margin: 0 0 50px 0;
        font-weight: 500;
        text-shadow: 0 1px 8px rgba(0,0,0,0.75);
    }}
    .title-slide .author span {{
        color: #b0b0b0;
        font-weight: 400;
    }}
    .title-slide .chips {{
        display: flex;
        justify-content: center;
        gap: 10px;
        flex-wrap: wrap;
        max-width: 720px;
        margin: 0 auto;
    }}
    .title-slide .chip {{
        display: inline-block;
        padding: 8px 18px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        color: #e8e8e8;
        font-size: 0.82rem;
        font-weight: 500;
        letter-spacing: 0.03em;
    }}
</style>

<div class="title-slide">
    <div class="accent-bar"></div>
    <h1>Air Quality Across Europe</h1>
    <h2>An End-to-End Analysis of PM2.5</h2>
    <p class="author">Ana Preto <span>— Ironhack Data Analytics Bootcamp, 2026</span></p>
    <div class="chips">
        <span class="chip">22 Countries</span>
        <span class="chip">8 Regions</span>
        <span class="chip">1,456 Stations</span>
        <span class="chip">82,754 Measurements</span>
        <span class="chip">2015–2023</span>
    </div>
</div>
""", unsafe_allow_html=True)
    
def slide_02_brief():
    st.markdown("# The Brief")
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### The Client")
        st.markdown("A **European air quality policy team** — modeled on the EEA and national environmental agencies.")
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### The Goal")
        st.markdown("Identify **where**, **when**, and **why** PM2.5 is worst — to prioritize intervention funding and design region-specific policies.")
    with col2:
        st.markdown("### Three Questions")
        st.markdown("**1. WHERE** is the problem worst?")
        st.markdown("**2. WHEN** does it peak?")
        st.markdown("**3. WHAT** can we predict and control?")
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("**WHO guideline:** 5 µg/m³ (annual PM2.5)")

def slide_03_data():
    st.markdown("# The Data")
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### EEA Air Quality")
        st.markdown("Ground-level measurements of PM2.5, PM10, NO₂, O₃, SO₂ from official European monitoring stations. 2015–2023.")
    with col2:
        st.markdown("### ERA5 Reanalysis (ECMWF)")
        st.markdown("Gridded weather: temperature, wind, pressure, precipitation, and **boundary layer height**. 0.25° resolution.")
    st.markdown("<br><hr>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Countries", "22")
    col2.metric("Regions", "8")
    col3.metric("Stations", "1,456")
    col4.metric("Station-months", "82,754")

def slide_04_where():
    st.markdown("# WHERE: A 4.1× Regional Spread")
    st.markdown("<br>", unsafe_allow_html=True)

    region_means = df_full.groupby("region")["pm25"].mean().sort_values(ascending=False)

    col1, col2, col3 = st.columns(3)
    col1.metric("Dirtiest region", "Western Balkans", f"{region_means.iloc[0]:.2f} µg/m³")
    col2.metric("Cleanest region", "Nordics", f"{region_means.iloc[-1]:.2f} µg/m³")
    col3.metric("Spread", "4.1×", f"{region_means.iloc[0]/region_means.iloc[-1]:.1f}")

    st.markdown("<br>", unsafe_allow_html=True)

    bar_df = region_means.reset_index()
    bar_df.columns = ["Region", "PM2.5"]
    fig = px.bar(
        bar_df.sort_values("PM2.5"),
        x="PM2.5", y="Region", orientation="h",
        color="Region", color_discrete_map=region_colors,
        text="PM2.5", height=480,
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(showlegend=False, margin=dict(l=0, r=50, t=10, b=0))
    fig.update_xaxes(title="Mean PM2.5 (µg/m³)")
    fig.update_yaxes(title="")
    st.plotly_chart(fig, width="stretch")

def slide_05_when():
    st.markdown("# WHEN: Five Seasonal Regimes")
    st.markdown("<br>", unsafe_allow_html=True)

    seasonal = df_full.groupby(["region", "month"])["pm25"].mean().reset_index()
    seasonal.columns = ["Region", "Month", "PM2.5"]

    fig = px.line(
        seasonal, x="Month", y="PM2.5", color="Region",
        markers=True, color_discrete_map=region_colors, height=480,
    )
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    fig.update_xaxes(dtick=1, title="Month")
    fig.update_yaxes(title="PM2.5 (µg/m³)")
    st.plotly_chart(fig, width="stretch")

    st.markdown("""
- **Extreme winter peaks:** Western Balkans (Jan 52), Turkey (Nov 31), Poland (Jan 31)
- **Moderate winter:** Central and Southern Europe — heating + traffic
- **Flatter Mediterranean:** Iberia — summer dust signature
- **Temperate maritime:** Western Europe (UK) — flat Jan–Apr, drops in May
- **Low & stable:** Nordics — 5–8 µg/m³ year-round
    """)

def slide_06_chemical():
    st.markdown("# Chemical Signatures: What's in the Air")
    st.markdown("*Interact to compare regional fingerprints.*")
    st.markdown("<br>", unsafe_allow_html=True)

    # Preset selector — drives BOTH charts
    preset = st.radio(
        "View",
        ["Iberia vs Central Europe", "Clean vs Polluted", "All regions"],
        horizontal=True,
        label_visibility="collapsed",
        key="chemical_preset",
    )

    preset_map = {
        "Iberia vs Central Europe": ["Iberia", "Central Europe"],
        "Clean vs Polluted":        ["Nordics", "Iberia", "Western Balkans"],
        "All regions":              list(region_colors.keys()),
    }
    selected = preset_map[preset]

    col1, col2 = st.columns(2)

    # ----------------------------------------------------------------
    # LEFT — SO2 (coal combustion marker)
    # ----------------------------------------------------------------
    with col1:
        st.markdown("##### SO₂ — coal combustion marker")
        so2 = (
            df_monthly.dropna(subset=["so2"])
            .groupby("region")["so2"].mean().round(2).reset_index()
        )
        so2 = so2[so2["region"].isin(selected)].sort_values("so2")
        fig = px.bar(so2, x="so2", y="region", orientation="h", height=420)
        fig.update_traces(marker_color="#17becf")
        fig.add_vline(
            x=20, line_dash="dash", line_color="red",
            annotation_text="EU limit (20 µg/m³)",
            annotation_position="top right",
            annotation_font_color="#ff6b6b", annotation_font_size=10,
        )
        fig.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            margin=dict(l=0, r=10, t=10, b=0),
        )
        fig.update_xaxes(
            title="Mean SO₂ (µg/m³)", range=[0, 25],
            gridcolor="rgba(255,255,255,0.08)",
        )
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------------
    # RIGHT — Dust ratio (mineral dust marker)
    # ----------------------------------------------------------------
    with col2:
        st.markdown("##### PM10 / PM2.5 ratio — dust marker")
        dust = (
            df_monthly
            .dropna(subset=["pm10", "pm25"])
            .assign(ratio=lambda x: x["pm10"] / x["pm25"].replace(0, float("nan")))
            .groupby(["region", "month"], as_index=False)["ratio"].mean()
        )
        dust = dust[dust["region"].isin(selected)]
        fig = px.line(
            dust, x="month", y="ratio", color="region",
            markers=True, color_discrete_map=region_colors,
            height=420,
            labels={"month": "Month", "ratio": "PM10/PM2.5", "region": "Region"},
        )
        # Summer band
        fig.add_vrect(
            x0=5.5, x1=9.5,
            fillcolor="rgba(255, 193, 7, 0.12)",
            layer="below", line_width=0,
        )
        # Dust threshold
        fig.add_hline(
            y=2.0, line_dash="dash", line_color="white", line_width=1.5,
            annotation_text="Dust threshold (2.0)",
            annotation_position="bottom right",
            annotation_font_color="white", annotation_font_size=10,
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            margin=dict(l=0, r=10, t=10, b=0),
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02,
                xanchor="center", x=0.5,
                bgcolor="rgba(0,0,0,0)", font={"size": 10},
            ),
        )
        fig.update_xaxes(dtick=1, gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------------
    # Interpretation — changes with the preset
    # ----------------------------------------------------------------
    interpretations = {
        "Iberia vs Central Europe": """
- **Iberia** rises above 2.0 in summer — the **Saharan dust signature**.
- **Central Europe** stays flat around 1.5 — **combustion-dominated** year-round.
- The SO₂ chart confirms: neither region has a coal problem.
        """,
        "Clean vs Polluted": """
- **Nordics:** lowest SO₂ (clean baseline) — but the **April dust ratio spike** is real. It reflects **spring road dust** from studded tires and winter sand, not pollution.
- **Iberia:** moderate SO₂ — its dust ratio crosses 2.0 in **summer**, the **Saharan dust signature**.
- **Western Balkans:** SO₂ near the EU limit — and its dust ratio stays **below** the threshold. That's expected: **coal combustion produces fine particles**, which push the ratio *down*, not up.
- **Same word, different sources.** "Pollution" in the Balkans is coal; "pollution" in Iberia is dust. The chemistry tells them apart.
        """,
        "All regions": """
- **SO₂:** Western Balkans (19.3) is 22× the Nordic level (0.9) — the largest spread of any pollutant.
- **Dust ratio:** only Iberia crosses the 2.0 threshold — the only dust-influenced region.
- **Two different fingerprints. Two different policy responses.**
        """,
    }
    st.markdown(interpretations[preset])

def slide_07_cities():
    st.markdown("# Cities: The Scale Where Policy Happens")
    st.markdown("<br>", unsafe_allow_html=True)

    fig = px.bar(
        city_summary.sort_values("mean"),
        x="mean", y="city", orientation="h", height=650,
    )
    fig.update_traces(marker_color="steelblue")
    fig.add_vline(x=5, line_dash="dash", line_color="red",
                  annotation_text="WHO guideline (5 µg/m³)",
                  annotation_position="top right")
    fig.update_layout(margin=dict(l=0, r=50, t=10, b=0), showlegend=False)
    fig.update_xaxes(title="Mean PM2.5 (µg/m³)")
    fig.update_yaxes(title="")
    st.plotly_chart(fig, width="stretch")

    st.markdown("""
**Sarajevo (29.6) is 5.4× Stockholm (5.5).**
**No city in the analysis meets the WHO annual guideline.**
    """)

def slide_08_model():
    st.markdown("# The Model: Predicting PM2.5")
    st.markdown("<br>", unsafe_allow_html=True)

    col_gauge, col_imp = st.columns([1, 1])

    with col_gauge:
        st.plotly_chart(create_r2_gauge(), use_container_width=True)

    with col_imp:
        st.markdown("##### Top predictors")
        imp = pd.DataFrame([
            {"Feature": "Nordics region",         "Importance": 0.148},
            {"Feature": "Western Balkans region", "Importance": 0.123},
            {"Feature": "Iberia region",          "Importance": 0.106},
            {"Feature": "Longitude",              "Importance": 0.058},
            {"Feature": "Eastern Europe region",  "Importance": 0.057},
            {"Feature": "Boundary layer height",  "Importance": 0.048},
            {"Feature": "Temperature",            "Importance": 0.043},
        ])
        fig = px.bar(
            imp.sort_values("Importance"),
            x="Importance", y="Feature", orientation="h",
            text="Importance", height=340,
        )
        fig.update_traces(
            marker_color="#17becf",
            texttemplate="%{text:.3f}", textposition="outside",
        )
        fig.update_layout(
            margin=dict(l=0, r=60, t=10, b=0),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(range=[0, 0.18], title="Feature importance",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
The model explains **71% of out-of-sample variance** — up from 21% in the baseline.
Three regional anchors (Nordics, Western Balkans, Iberia) plus weather features drive the predictions.
Boundary layer height entered the top 6, validating the physics-first approach.
    """)

def slide_09_demo():
    st.markdown("# Interactive Demo: Test a Policy Scenario")
    st.markdown("*Adjust two scenarios side by side and see how the model estimates PM2.5.*")
    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("##### Scenario A")
        a_region = st.selectbox("Region ", list(region_config.keys()), key="d_a_region")
        a_stype = st.selectbox("Station type ", ["background", "industrial", "traffic"], key="d_a_stype")
        a_month = st.slider("Month ", 1, 12, 1, key="d_a_month")
        a_temp = st.selectbox("Temperature ", ["Cold", "Typical", "Warm"], index=0, key="d_a_temp")

    with col_b:
        st.markdown("##### Scenario B")
        b_region = st.selectbox("Region  ", list(region_config.keys()), key="d_b_region", index=1)
        b_stype = st.selectbox("Station type  ", ["background", "industrial", "traffic"], key="d_b_stype")
        b_month = st.slider("Month  ", 1, 12, 7, key="d_b_month")
        b_temp = st.selectbox("Temperature  ", ["Cold", "Typical", "Warm"], index=2, key="d_b_temp")

    pred_a = predict_scenario(a_region, a_stype, a_month, a_temp)
    pred_b = predict_scenario(b_region, b_stype, b_month, b_temp)

    st.markdown("---")
    col_ma, col_mb, col_diff = st.columns(3)
    col_ma.metric("Scenario A", f"{pred_a:.1f} µg/m³")
    col_mb.metric("Scenario B", f"{pred_b:.1f} µg/m³")
    diff = pred_b - pred_a
    diff_pct = (diff / pred_a) * 100 if pred_a > 0 else 0
    col_diff.metric("Difference (B − A)", f"{diff:+.1f} µg/m³", f"{diff_pct:+.0f}%")

def slide_10_recommendations():
    st.markdown("# Recommendations")
    st.markdown("<br>", unsafe_allow_html=True)

    recs = pd.DataFrame([
        ("Western Balkans",     "Coal phase-out (heating + power)", "SO₂ = 3.5× EU average"),
        ("Eastern + SE Europe", "Coal transition + traffic",        "Temperature dominates"),
        ("Central + Southern",  "Traffic + heating standards",      "Winter peaks from heating"),
        ("Iberia",              "Dust alerts + urban traffic",      "PM10/PM2.5 > 2.0"),
        ("Western Europe",      "Traffic electrification",          "NO₂ elevated"),
        ("Nordics",             "Maintain current standards",       "Already cleanest"),
    ], columns=["Region", "Priority intervention", "Evidence"])

    st.dataframe(recs, width="stretch", hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Limitations")
    st.markdown("""
- **Extreme-value bias remains** (−5.3 µg/m³) — model underestimates the worst events
- **Monthly resolution only** — daily spikes are averaged out
- **Turkey missing 2023** — data not yet published to EEA
- **No emission inventories or satellite data** — future work
    """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Thank you — Questions?")
    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔎 Explore the full dashboard", width="stretch"):
        st.session_state.mode = "explorer"
        st.rerun()

# ===========================================================================
# PRESENTATION NAV
# ===========================================================================

def presentation_nav():
    col1, col2, col3 = st.columns([1, 4, 1])
    with col1:
        if st.button("← Back", disabled=st.session_state.slide == 1, width="stretch"):
            st.session_state.slide -= 1
            st.rerun()
    with col2:
        st.markdown(
            f"<div style='text-align:center;color:#666;padding-top:8px'>"
            f"Slide {st.session_state.slide} of 10</div>",
            unsafe_allow_html=True,
        )
    with col3:
        if st.button("Next →", disabled=st.session_state.slide == 10, width="stretch"):
            st.session_state.slide += 1
            st.rerun()

# ===========================================================================
# EXPLORER MODE
# ===========================================================================

def explorer_mode():
    if st.button("← Back to Presentation"):
        st.session_state.mode = "presentation"
        st.rerun()

    st.title("🌍 Air Quality Across Europe — Full Dashboard")
    st.markdown("**An End-to-End Analysis of PM2.5 — 22 countries, 8 regions, 2015–2023**")
    st.markdown("---")

    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    regions_available = sorted(df_full["region"].dropna().unique())
    region_choice = st.sidebar.multiselect("Region", regions_available, default=regions_available)
    year_range = st.sidebar.slider("Year range", int(df_full["year"].min()),
                                   int(df_full["year"].max()),
                                   (int(df_full["year"].min()), int(df_full["year"].max())))
    stype_choice = st.sidebar.multiselect("Station type",
                                          sorted(df_full["station_type"].dropna().unique()),
                                          default=sorted(df_full["station_type"].dropna().unique()))
    area_choice = st.sidebar.multiselect("Station area", ["urban", "suburban", "rural"],
                                         default=["urban", "suburban", "rural"])

    df = df_full[
        (df_full["region"].isin(region_choice))
        & (df_full["year"].between(year_range[0], year_range[1]))
        & (df_full["station_type"].isin(stype_choice))
        & (df_full["area_group"].isin(area_choice))
    ].copy()

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Filtered:** {len(df):,} rows · {df['station_id'].nunique()} stations")

    if len(df) == 0:
        st.warning("No data matches the current filters.")
        st.stop()

    # KPI Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall PM2.5", f"{df['pm25'].mean():.2f} µg/m³")
    region_means = df.groupby("region")["pm25"].mean().sort_values()
    col2.metric(f"Cleanest: {region_means.index[0]}", f"{region_means.iloc[0]:.2f} µg/m³")
    col3.metric(f"Dirtiest: {region_means.index[-1]}", f"{region_means.iloc[-1]:.2f} µg/m³")
    col4.metric("Stations", f"{df['station_id'].nunique()}")

    st.markdown("---")

    # Seasonal
    st.subheader("Seasonal Pattern by Region")
    seasonal = df.groupby(["region", "month"])["pm25"].mean().reset_index()
    seasonal.columns = ["Region", "Month", "PM2.5"]
    fig = px.line(seasonal, x="Month", y="PM2.5", color="Region",
                  markers=True, color_discrete_map=region_colors, height=400)
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

    # Map
    st.subheader("Monitoring Station Network")
    station_avg = (df.groupby(["station_id", "region", "latitude", "longitude"])
        .agg(avg_pm25=("pm25", "mean")).reset_index())
    fig_map = px.scatter_map(
        station_avg, lat="latitude", lon="longitude",
        color="avg_pm25", size="avg_pm25",
        color_continuous_scale="RdYlGn_r", size_max=12,
        zoom=3, center={"lat": 50, "lon": 12},
        map_style="carto-positron", height=550,
    )
    fig_map.update_coloraxes(cmin=5, cmax=22)
    st.plotly_chart(fig_map, width="stretch")

    # Trend
    st.subheader("How PM2.5 Has Changed Over Time")
    yearly = df.groupby(["region", "year"])["pm25"].mean().reset_index()
    yearly.columns = ["Region", "Year", "PM2.5"]
    fig = px.line(yearly, x="Year", y="PM2.5", color="Region",
                  markers=True, color_discrete_map=region_colors, height=400)
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

    # Station type
    st.subheader("Sources: Traffic, Industry, Background")
    stype = df.groupby(["region", "station_type"])["pm25"].mean().reset_index()
    stype.columns = ["Region", "Station Type", "PM2.5"]
    fig = px.bar(stype, x="Station Type", y="PM2.5", color="Region",
                 barmode="group", color_discrete_map=region_colors, height=450)
    st.plotly_chart(fig, width="stretch")

    # Model results
    st.markdown("---")
    st.subheader("Predicting PM2.5 with Machine Learning")
    col_a, col_b = st.columns(2)
    with col_a:
        model_df = pd.DataFrame([
            {"Model": "Linear Regression", "R²": 0.531},
            {"Model": "Random Forest",     "R²": 0.644},
            {"Model": "XGBoost",           "R²": 0.694},
            {"Model": "XGBoost (tuned)",   "R²": 0.710},
        ])
        fig = px.bar(model_df, x="Model", y="R²", text_auto=".3f",
                     title="Test R² by model")
        fig.update_traces(marker_color="steelblue")
        fig.update_xaxes(tickangle=-30)
        st.plotly_chart(fig, width="stretch")
    with col_b:
        imp = pd.DataFrame([
            {"Feature": "region_Nordics",         "Importance": 0.148},
            {"Feature": "region_Western Balkans", "Importance": 0.123},
            {"Feature": "region_Iberia",          "Importance": 0.106},
            {"Feature": "longitude",              "Importance": 0.058},
            {"Feature": "region_Eastern Europe",  "Importance": 0.057},
        ])
        fig = px.bar(imp.sort_values("Importance"), x="Importance",
                     y="Feature", orientation="h", title="Top predictors")
        fig.update_traces(marker_color="seagreen")
        st.plotly_chart(fig, width="stretch")

    # Dust signature
    st.markdown("---")
    st.subheader("The Dust Fingerprint")
    dust = (df_monthly
        .dropna(subset=["pm10", "pm25"])
        .assign(ratio=lambda x: x["pm10"] / x["pm25"].replace(0, float("nan")))
        .groupby(["region", "month"], as_index=False)["ratio"].mean())
    dust.columns = ["Region", "Month", "Ratio"]
    fig = px.line(dust, x="Month", y="Ratio", color="Region",
                  markers=True, color_discrete_map=region_colors, height=420)
    fig.add_hline(y=2.0, line_dash="dash", line_color="gray",
                  annotation_text="Dust threshold")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

    # Multi-pollutant
    st.markdown("---")
    st.subheader("Multi-Pollutant Analysis")

    df_mp = df_monthly[
        (df_monthly["region"].isin(region_choice))
        & (df_monthly["year"].between(year_range[0], year_range[1]))
        & (df_monthly["station_type"].isin(stype_choice))
        & (df_monthly["area_group"].isin(area_choice))
    ].copy()

    pollutants = ["pm25", "pm10", "no2", "o3", "so2"]
    regional_poll = df_mp.groupby("region")[pollutants].mean()
    eu_mean = df_mp[pollutants].mean()
    normalized = (regional_poll / eu_mean).round(2)
    fig = px.imshow(normalized, text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    color_continuous_midpoint=1.0, aspect="auto",
                    title="Chemical fingerprints (ratio to EU average)")
    st.plotly_chart(fig, width="stretch")

    # City analysis
    st.markdown("---")
    st.subheader("City-Level Analysis")
    fig = px.bar(city_summary.sort_values("mean"),
                 x="mean", y="city", orientation="h", height=700)
    fig.update_traces(marker_color="steelblue")
    fig.add_vline(x=5, line_dash="dash", line_color="red")
    st.plotly_chart(fig, width="stretch")

# ===========================================================================
# ROUTER
# ===========================================================================

if st.session_state.mode == "presentation":
    presentation_nav()

    st.markdown("""
    <style>
        /* Presentation mode: full-bleed the main container horizontally. */
        body {
            margin: 0 !important;
        }
        .block-container,
        [data-testid="stAppViewBlockContainer"],
        [data-testid="stMainBlockContainer"],
        [data-testid="stMain"],
        section.main > div.block-container,
        .main .block-container,
        .appview-container .block-container {
            padding-left: 0 !important;
            padding-right: 0 !important;
            max-width: 100% !important;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("---")

    slide_fns = {
        1: slide_01_title,
        2: slide_02_brief,
        3: slide_03_data,
        4: slide_04_where,
        5: slide_05_when,
        6: slide_06_chemical,
        7: slide_07_cities,
        8: slide_08_model,
        9: slide_09_demo,
        10: slide_10_recommendations,
    }
    slide_fns[st.session_state.slide]()
else:
    explorer_mode()

# Footer
st.markdown("---")
st.caption("Built with Streamlit · Data: EEA + ERA5 · Model: XGBoost (R² = 0.710)")