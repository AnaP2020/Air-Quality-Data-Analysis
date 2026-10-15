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

@st.cache_data
def get_station_city_map(_df_full):
    """Precompute station → nearest city mapping. Cached — heavy NN fit runs once."""
    station_meta = _df_full[["station_id", "latitude", "longitude"]].drop_duplicates()
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(major_cities[["lat", "lon"]].values)
    distances, indices = nn.kneighbors(station_meta[["latitude", "longitude"]].values)
    station_meta["city"] = major_cities.iloc[indices.flatten()]["city"].values
    station_meta["distance_km"] = distances.flatten() * 111
    return station_meta[["station_id", "city", "distance_km"]]

city_country = {
    "Lisbon": "Portugal", "Porto": "Portugal",
    "Madrid": "Spain", "Barcelona": "Spain", "Valencia": "Spain", "Seville": "Spain",
    "Paris": "France", "Lyon": "France", "Marseille": "France",
    "Berlin": "Germany", "Munich": "Germany", "Hamburg": "Germany", "Frankfurt": "Germany",
    "Prague": "Czechia", "Vienna": "Austria", "Bratislava": "Slovakia",
    "London": "United Kingdom", "Manchester": "United Kingdom", "Birmingham": "United Kingdom",
    "Brussels": "Belgium", "Antwerp": "Belgium",
    "Amsterdam": "Netherlands", "Rotterdam": "Netherlands",
    "Rome": "Italy", "Milan": "Italy", "Naples": "Italy", "Turin": "Italy",
    "Athens": "Greece", "Thessaloniki": "Greece",
    "Warsaw": "Poland", "Krakow": "Poland",
    "Bucharest": "Romania",
    "Stockholm": "Sweden", "Gothenburg": "Sweden",
    "Helsinki": "Finland", "Oslo": "Norway",
    "Istanbul": "Turkey", "Ankara": "Turkey", "Izmir": "Turkey",
    "Sarajevo": "Bosnia and Herzegovina",
    "Skopje": "North Macedonia",
    "Belgrade": "Serbia",
    "Pristina": "Kosovo",
}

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
            "font": {"size": 16, "color": "#c0c0c0", "family": "Inter"},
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
    st.markdown("""
<style>
    .title-slide {
        position: relative;
        min-height: 72vh;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        padding: 80px 60px;
        text-align: center;
        font-family: 'Inter', 'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, sans-serif;
        margin-left: calc(-50vw + 50%);
        margin-right: calc(-50vw + 50%);
        width: 100vw;
        border-radius: 0;
        overflow: hidden;
        background-color: #0a0d14;
        background-image:
            radial-gradient(ellipse 60% 55% at 18% 25%, rgba(44, 160, 44, 0.32), transparent 70%),
            radial-gradient(ellipse 55% 50% at 82% 20%, rgba(255, 193, 7, 0.24), transparent 70%),
            radial-gradient(ellipse 70% 55% at 50% 95%, rgba(214, 39, 40, 0.22), transparent 70%),
            radial-gradient(ellipse 50% 60% at 92% 70%, rgba(23, 190, 207, 0.20), transparent 70%),
            linear-gradient(180deg, #080b11 0%, #0f131b 55%, #080b11 100%);
    }
    .title-slide::after {
        content: '';
        position: absolute;
        inset: 0;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
        opacity: 0.09;
        mix-blend-mode: screen;
        pointer-events: none;
        z-index: 0;
    }
    .title-slide > * {
        position: relative;
        z-index: 1;
    }
    .title-slide .accent-bar {
        width: 320px;
        height: 6px;
        margin: 0 0 55px 0;
        border-radius: 3px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
    }
    .title-slide h1 {
        font-size: 4rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: #ffffff;
        margin: 0 0 20px 0;
        line-height: 1.05;
        text-shadow: 0 2px 30px rgba(0,0,0,0.7);
    }
    .title-slide h2 {
        font-size: 1.5rem;
        font-weight: 400;
        color: #cfcfcf;
        margin: 0 0 40px 0;
        letter-spacing: 0.015em;
        text-shadow: 0 1px 14px rgba(0,0,0,0.7);
    }
    .title-slide .author {
        font-size: 1.1rem;
        color: #f0f0f0;
        margin: 0;
        font-weight: 500;
        letter-spacing: 0.01em;
        text-shadow: 0 1px 10px rgba(0,0,0,0.7);
    }
    .title-slide .author span {
        color: #9a9a9a;
        font-weight: 400;
    }
</style>

<div class="title-slide">
    <div class="accent-bar"></div>
    <h1>Air Quality Across Europe</h1>
    <h2>An End-to-End Analysis of PM2.5</h2>
    <p class="author">Ana Preto <span>— Ironhack Data Analytics Bootcamp, October 2026</span></p>
</div>
""", unsafe_allow_html=True)
    
def slide_02_brief():
    st.markdown("""
<style>
    .content-header {
        margin: 0 0 40px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>The Brief</h1>
    <p class="subtitle">Why this project exists — and the three questions it answers</p>
</div>
""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### The Client")
        st.markdown(
            "A **European air quality policy team** — modeled on the "
            "European Environment Agency and national environmental agencies."
        )
        st.markdown("")
        st.markdown("#### The Goal")
        st.markdown(
            "Identify **where**, **when**, and **why** fine particulate "
            "pollution is worst — **the pollutant with the largest health "
            "burden in Europe** — to prioritize intervention funding and "
            "design region-specific policies."
        )

    with col2:
        st.markdown("#### Three Questions")
        st.markdown("**1. WHERE** is the problem worst?")
        st.markdown("**2. WHEN** does it peak?")
        st.markdown("**3. WHY** is it worst there?")

def slide_03_regions():
    import base64

    st.markdown("""
<style>
    .content-header {
        margin: 0 0 28px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .region-map {
        width: 100%;
        height: 420px;
        object-fit: contain;
        display: block;
        border-radius: 6px;
    }
    .region-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        column-gap: 26px;
        row-gap: 26px;
    }
    .region-name {
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0 0 5px 0;
        line-height: 1.2;
    }
    .region-countries {
        color: #d0d0d0;
        font-size: 0.92rem;
        line-height: 1.45;
        margin: 0;
    }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>The Regions</h1>
    <p class="subtitle">22 countries, grouped into 8 regions for analysis</p>
</div>
""", unsafe_allow_html=True)

    col_map, col_list = st.columns([1.6, 1])

    with col_map:
        map_path = Path("reports/europe_map.png")
        if map_path.exists():
            map_b64 = base64.b64encode(map_path.read_bytes()).decode()
            st.markdown(
                f'<img class="region-map" src="data:image/png;base64,{map_b64}">',
                unsafe_allow_html=True,
            )
        else:
            st.warning("Map not found at reports/europe_map.png")

    with col_list:
        regions = [
            ("Nordics",              "#2ca02c", "Sweden · Finland · Norway"),
            ("Central Europe",       "#1f77b4", "France · Germany · Czechia · Slovakia · Austria"),
            ("Iberia",               "#ff7f0e", "Portugal · Spain"),
            ("Western Balkans",      "#e377c2", "Bosnia & Herzegovina · North Macedonia · Serbia · Kosovo"),
            ("Western Europe",       "#9467bd", "United Kingdom · Belgium · Netherlands"),
            ("Eastern Europe",       "#d62728", "Poland · Romania"),
            ("Southern Europe",      "#17becf", "Italy · Greece"),
            ("Southeastern Europe",  "#8c564b", "Turkey"),
        ]

        cells_html = ""
        for name, color, countries in regions:
            cells_html += (
                f'<div>'
                f'<div class="region-name" style="color:{color};">{name}</div>'
                f'<div class="region-countries">{countries}</div>'
                f'</div>'
            )

        st.markdown(f'<div class="region-grid">{cells_html}</div>', unsafe_allow_html=True)

def slide_04_glossary():
    import base64

    st.markdown("""
<style>
    .content-header {
        margin: 0 0 26px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .glossary-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 14px;
        margin-bottom: 20px;
    }
    .term-card {
        background: rgba(255, 255, 255, 0.035);
        border-left: 3px solid;
        border-radius: 5px;
        padding: 14px 16px;
    }
    .term-name {
        font-size: 1.02rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        letter-spacing: 0.01em;
    }
    .term-desc {
        font-size: 0.83rem;
        color: #d0d0d0;
        line-height: 1.45;
        margin: 0;
    }
    .bottom-band {
        display: grid;
        grid-template-columns: 2fr 1fr;
        gap: 18px;
        align-items: stretch;
    }
    .blh-art {
        background: rgba(255, 255, 255, 0.035);
        border-left: 3px solid #ffc107;
        border-radius: 5px;
        padding: 14px 18px 10px 18px;
    }
    .who-callout {
        background: rgba(255, 193, 7, 0.08);
        border-left: 3px solid #ffc107;
        border-radius: 5px;
        padding: 18px 20px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .who-label {
        font-size: 0.75rem;
        color: #ffc107;
        letter-spacing: 0.09em;
        font-weight: 600;
        margin-bottom: 8px;
        text-transform: uppercase;
    }
    .who-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 6px 0;
        line-height: 1.1;
    }
    .who-note {
        font-size: 0.8rem;
        color: #d0d0d0;
        margin: 0;
        line-height: 1.4;
    }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>Six Terms</h1>
    <p class="subtitle">The vocabulary behind everything that follows</p>
</div>
""", unsafe_allow_html=True)

    terms = [
        ("PM2.5", "#d62728",
         "Fine particles ≤ 2.5 µm. Small enough to penetrate deep into the lungs — the primary outcome analyzed here."),
        ("PM10",  "#ff7f0e",
         "Particles ≤ 10 µm. Compared with PM2.5 to identify dust and resuspension signatures."),
        ("NO₂",   "#17becf",
         "Traffic and combustion marker. Helps identify urban and transport-related sources."),
        ("O₃",    "#2ca02c",
         "Ground-level ozone. A secondary pollutant that reveals regional and summer-season chemistry."),
        ("SO₂",   "#9467bd",
         "Coal and heavy-fuel combustion marker. Especially informative for the Western Balkans coal signature."),
        ("BLH",   "#ffc107",
         "Boundary layer height — the atmospheric mixing depth. Low BLH traps pollution near the surface; high BLH disperses it."),
    ]

    cards_html = ""
    for name, color, desc in terms:
        cards_html += (
            f'<div class="term-card" style="border-left-color:{color};">'
            f'<div class="term-name" style="color:{color};">{name}</div>'
            f'<div class="term-desc">{desc}</div>'
            f'</div>'
        )

    st.markdown(f'<div class="glossary-grid">{cards_html}</div>', unsafe_allow_html=True)

    svg_content = '''<svg viewBox="0 0 480 130" xmlns="http://www.w3.org/2000/svg">
  <g>
    <text x="115" y="14" text-anchor="middle" fill="#d62728" font-size="10" font-weight="700" letter-spacing="1.5">LOW BLH</text>
    <text x="115" y="27" text-anchor="middle" fill="#888" font-size="9">winter trapping</text>
    <path d="M 15 72 Q 115 66 215 72" stroke="#d62728" stroke-dasharray="4 3" fill="none" stroke-width="1.5"/>
    <circle cx="40" cy="82" r="1.6" fill="#d62728" opacity="0.8"/>
    <circle cx="75" cy="78" r="1.6" fill="#d62728" opacity="0.8"/>
    <circle cx="110" cy="84" r="1.6" fill="#d62728" opacity="0.8"/>
    <circle cx="145" cy="80" r="1.6" fill="#d62728" opacity="0.8"/>
    <circle cx="180" cy="82" r="1.6" fill="#d62728" opacity="0.8"/>
    <line x1="10" y1="110" x2="220" y2="110" stroke="#4a5568" stroke-width="1"/>
    <rect x="35" y="94" width="14" height="16" fill="#4a5568"/>
    <rect x="55" y="86" width="18" height="24" fill="#4a5568"/>
    <rect x="80" y="98" width="12" height="12" fill="#4a5568"/>
    <rect x="100" y="88" width="16" height="22" fill="#4a5568"/>
    <rect x="125" y="96" width="14" height="14" fill="#4a5568"/>
    <rect x="150" y="90" width="18" height="20" fill="#4a5568"/>
    <line x1="64" y1="86" x2="64" y2="74" stroke="#d62728" stroke-width="1.5"/>
    <polygon points="64,72 61,78 67,78" fill="#d62728"/>
    <line x1="108" y1="88" x2="108" y2="74" stroke="#d62728" stroke-width="1.5"/>
    <polygon points="108,72 105,78 111,78" fill="#d62728"/>
    <line x1="159" y1="90" x2="159" y2="74" stroke="#d62728" stroke-width="1.5"/>
    <polygon points="159,72 156,78 162,78" fill="#d62728"/>
  </g>
  <g transform="translate(240, 0)">
    <text x="115" y="14" text-anchor="middle" fill="#2ca02c" font-size="10" font-weight="700" letter-spacing="1.5">HIGH BLH</text>
    <text x="115" y="27" text-anchor="middle" fill="#888" font-size="9">stronger mixing</text>
    <path d="M 15 50 Q 115 44 215 50" stroke="#2ca02c" stroke-dasharray="4 3" fill="none" stroke-width="1.5"/>
    <circle cx="45" cy="40" r="1.4" fill="#2ca02c" opacity="0.55"/>
    <circle cx="80" cy="34" r="1.4" fill="#2ca02c" opacity="0.45"/>
    <circle cx="120" cy="42" r="1.4" fill="#2ca02c" opacity="0.5"/>
    <circle cx="155" cy="36" r="1.4" fill="#2ca02c" opacity="0.45"/>
    <circle cx="190" cy="40" r="1.4" fill="#2ca02c" opacity="0.5"/>
    <line x1="10" y1="110" x2="220" y2="110" stroke="#4a5568" stroke-width="1"/>
    <rect x="35" y="94" width="14" height="16" fill="#4a5568"/>
    <rect x="55" y="86" width="18" height="24" fill="#4a5568"/>
    <rect x="80" y="98" width="12" height="12" fill="#4a5568"/>
    <rect x="100" y="88" width="16" height="22" fill="#4a5568"/>
    <rect x="125" y="96" width="14" height="14" fill="#4a5568"/>
    <rect x="150" y="90" width="18" height="20" fill="#4a5568"/>
    <line x1="64" y1="86" x2="64" y2="30" stroke="#2ca02c" stroke-width="1.5"/>
    <polygon points="64,28 61,34 67,34" fill="#2ca02c"/>
    <line x1="108" y1="88" x2="108" y2="30" stroke="#2ca02c" stroke-width="1.5"/>
    <polygon points="108,28 105,34 111,34" fill="#2ca02c"/>
    <line x1="159" y1="90" x2="159" y2="30" stroke="#2ca02c" stroke-width="1.5"/>
    <polygon points="159,28 156,34 162,34" fill="#2ca02c"/>
  </g>
</svg>'''

    svg_b64 = base64.b64encode(svg_content.encode("utf-8")).decode()

    st.markdown(f"""
<div class="bottom-band">
  <div class="blh-art">
    <img src="data:image/svg+xml;base64,{svg_b64}" style="width:100%; height:auto; display:block;">
  </div>
  <div class="who-callout">
    <div class="who-label">WHO annual guideline</div>
    <div class="who-value">5 µg/m³</div>
    <div class="who-note">The reference line used throughout this analysis — and the bar most European urban areas fail to meet.</div>
  </div>
</div>
""", unsafe_allow_html=True)

def slide_05_data():
    st.markdown("""
<style>
    .content-header {
        margin: 0 0 32px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .pipeline-line {
        margin: 26px 0 26px 0;
        padding: 18px 24px;
        background: rgba(255, 255, 255, 0.06);
        border-left: 4px solid #17becf;
        border-radius: 4px;
        font-size: 0.98rem;
        color: #e0e0e0;
        line-height: 1.5;
    }
    .pipeline-line .arrow {
        color: #999;
        margin: 0 8px;
    }
    .station-caption {
        margin: 22px 0 0 0;
        padding: 16px 22px;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 4px;
        font-size: 0.88rem;
        color: #e0e0e0;
        line-height: 1.6;
        text-align: center;
    }
    .station-caption b { color: #ffffff; }
    .scope-footer {
        margin-top: 22px;
        font-size: 0.85rem;
        color: #c0c0c0;
        letter-spacing: 0.03em;
        text-align: center;
    }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>The Data</h1>
    <p class="subtitle">Two public sources — joined into a reproducible analytical pipeline</p>
</div>
""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### EEA Air Quality")
        st.markdown(
            "Ground-level PM2.5, PM10, NO₂, O₃, SO₂ from official "
            "European monitoring stations. 2015–2023."
        )
    with col2:
        st.markdown("#### ERA5 Reanalysis (ECMWF)")
        st.markdown(
            "Gridded weather: temperature, wind, pressure, precipitation, "
            "and **boundary layer height**. 0.25° resolution."
        )

    st.markdown("""
<div class="pipeline-line">
    EEA station data + ERA5 reanalysis
    <span class="arrow">→</span>
    SQL quality filters &amp; monthly aggregation
    <span class="arrow">→</span>
    Statistics + XGBoost validation
</div>
""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Countries", "22")
    col2.metric("Coverage filter", "75%")
    col3.metric("Stations", "1,456")
    col4.metric("Station-months", "82,754")

    st.markdown(
        '<div class="station-caption">'
        'A <b>station</b> is an official monitoring site — classified as '
        '<b>background</b> (rural reference), <b>traffic</b> (roadside) or '
        '<b>industrial</b> (near factories). Each reports hourly; '
        'aggregated here to monthly averages.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="scope-footer">'
        'Mainland Europe focus · PM2.5 monthly averages · '
        'stations required ≥ 75% monthly coverage to enter the analysis'
        '</div>',
        unsafe_allow_html=True,
    )

def slide_06_where():
    st.markdown("""
<style>
    .content-header {
        margin: 0 0 28px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .baseline-section {
        margin-top: 100px;
        padding-top: 40px;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
    }
    .baseline-header {
        margin: 0 0 24px 0;
    }
    .baseline-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .baseline-header h2 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .baseline-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .station-explainer {
        font-size: 0.85rem;
        color: #c0c0c0;
        margin: 0 0 20px 0;
        line-height: 1.6;
    }
    .station-explainer b { color: #ffffff; }
    .trap-compare {
        display: flex;
        align-items: center;
        gap: 24px;
        margin: 20px 0 0 0;
    }
    .trap-side {
        flex: 1;
    }
    .trap-tag {
        font-size: 0.78rem;
        color: #c0c0c0;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 12px;
    }
    .trap-bar-track {
        position: relative;
        height: 56px;
        background: rgba(255, 255, 255, 0.04);
        border-radius: 6px;
    }
    .trap-bar-fill {
        height: 100%;
        border-radius: 6px 0 0 6px;
    }
    .trap-bar-value {
        position: absolute;
        top: 50%;
        right: 14px;
        transform: translateY(-50%);
        font-size: 1.9rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        white-space: nowrap;
        color: #ffffff;
    }
    .trap-versus {
        font-size: 2.5rem;
        font-weight: 800;
        color: #888;
        flex-shrink: 0;
        padding-top: 30px;
    }
    .trap-takeaway {
        margin-top: 26px;
        padding: 20px 26px;
        background: rgba(255, 255, 255, 0.04);
        border-left: 4px solid #ffc107;
        border-radius: 4px;
        font-size: 1rem;
        color: #e0e0e0;
        line-height: 1.6;
        text-align: center;
    }
    .trap-takeaway b { color: #ffffff; }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>WHERE — A 4.1× Regional Spread</h1>
    <p class="subtitle">Mean PM2.5 concentration by region, 2015–2023</p>
</div>
""", unsafe_allow_html=True)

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
        text="PM2.5", height=420,
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")

    fig.add_vline(
        x=5, line_dash="dash", line_color="#d62728", line_width=1.5,
    )
    fig.add_annotation(
        x=5, xref="x",
        y=1.08, yref="paper",
        text="WHO guideline · 5 µg/m³",
        showarrow=False,
        font=dict(color="#ff6b6b", size=11),
        xanchor="left",
    )

    fig.update_layout(
        showlegend=False,
        margin=dict(l=0, r=60, t=50, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ffffff"},
    )
    fig.update_xaxes(title="Mean PM2.5 (µg/m³)",
                     gridcolor="rgba(255,255,255,0.08)",
                     range=[0, 30])
    fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div style="font-size:0.85rem;color:#c0c0c0;text-align:center;margin-top:8px;">'
        'Every region exceeds the WHO annual guideline · '
        'Kruskal-Wallis H = 20,505 · p &lt; 0.001'
        '</div>',
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # BASELINE TRAP — below the fold
    # ------------------------------------------------------------------
    wb_bg = df_full[
        (df_full["region"] == "Western Balkans") &
        (df_full["station_type"] == "background")
    ]["pm25"].mean()

    we_traffic = df_full[
        (df_full["region"] == "Western Europe") &
        (df_full["station_type"] == "traffic")
    ]["pm25"].mean()

    st.markdown("""
<div class="baseline-section">
    <div class="baseline-header">
        <div class="accent"></div>
        <h2>The Baseline Trap</h2>
        <p class="subtitle">Where you live overrides what you live next to.</p>
    </div>
</div>
""", unsafe_allow_html=True)

    st.markdown(
        '<div class="station-explainer">'
        '<b>Traffic</b> = roadside monitors · '
        '<b>Background</b> = rural reference sites. '
        'Even the rural baseline of the worst region exceeds the worst-case station type in the cleanest-west region.'
        '</div>',
        unsafe_allow_html=True,
    )

    max_val = max(we_traffic, wb_bg)
    we_pct = (we_traffic / max_val) * 100
    wb_pct = (wb_bg / max_val) * 100

    st.markdown(f"""
<div class="trap-compare">
    <div class="trap-side">
        <div class="trap-tag">Western Europe · Traffic station</div>
        <div class="trap-bar-track">
            <div class="trap-bar-fill" style="width:{we_pct:.1f}%; background:#9467bd;"></div>
            <div class="trap-bar-value">{we_traffic:.1f}</div>
        </div>
    </div>
    <div class="trap-versus">&gt;</div>
    <div class="trap-side">
        <div class="trap-tag">Western Balkans · Background station</div>
        <div class="trap-bar-track">
            <div class="trap-bar-fill" style="width:{wb_pct:.1f}%; background:#e377c2;"></div>
            <div class="trap-bar-value">{wb_bg:.1f}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    st.markdown(
        '<div class="trap-takeaway">'
        '<b>Where you are matters more than what kind of station you are.</b> '
        'Regional-scale intervention — coal, heating, industry — outperforms station-scale fixes.'
        '</div>',
        unsafe_allow_html=True,
    )

def slide_07_when():
    st.markdown("""
<style>
    .content-header {
        margin: 0 0 28px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .when-notes {
        font-size: 0.9rem;
        color: #cfcfcf;
        line-height: 1.7;
        margin-top: 12px;
    }
    .when-notes b {
        color: #ffffff;
    }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>WHEN — Five Seasonal Regimes</h1>
    <p class="subtitle">There is no single European seasonality — five intervention calendars</p>
</div>
""", unsafe_allow_html=True)

    seasonal = df_full.groupby(["region", "month"])["pm25"].mean().reset_index()
    seasonal.columns = ["Region", "Month", "PM2.5"]

    fig = px.line(
        seasonal, x="Month", y="PM2.5", color="Region",
        markers=True, color_discrete_map=region_colors, height=380,
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ffffff"},
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="center", x=0.5,
            bgcolor="rgba(0,0,0,0)", font={"size": 10},
        ),
    )
    fig.update_xaxes(dtick=1, title="Month",
                     gridcolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(title="PM2.5 (µg/m³)",
                     gridcolor="rgba(255,255,255,0.08)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
<div class="when-notes">
<b>Extreme winter peaks:</b> Western Balkans (Jan 52), Southeastern Europe (Nov 31), Eastern Europe (Jan 31) — coal-driven, health-critical<br>
<b>Flatter Mediterranean:</b> Iberia — summer dust signature<br>
<b>Winter–spring plateau:</b> Western Europe — heating-independent baseline<br>
<b>Low &amp; stable:</b> Nordics — 5–8 µg/m³ year-round
</div>
""", unsafe_allow_html=True)

def slide_08_fingerprints():
    import plotly.graph_objects as go
    from pathlib import Path
    import pandas as pd

    st.markdown("""
<style>
    .content-header {
        margin: 0 0 20px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .radar-note {
        font-size: 0.85rem;
        color: #c0c0c0;
        text-align: center;
        margin-top: 8px;
        letter-spacing: 0.02em;
    }
    .radar-note b { color: #e8e8e8; }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>Different Places, Different Fingerprints</h1>
    <p class="subtitle">Regional pollutant ratios vs the European average — 1.0 = EU average</p>
</div>
""", unsafe_allow_html=True)

    csv_path = Path("app_data/radar_ratios.csv")
    ratios_df = pd.read_csv(csv_path).set_index("region")

    selected_regions = [
        "Nordics",
        "Western Balkans",
        "Southeastern Europe",
        "Iberia",
        "Western Europe",
    ]

    pollutants = [
        ("PM2.5", "pm25"),
        ("PM10",  "pm10"),
        ("NO₂",   "no2"),
        ("O₃",    "o3"),
        ("SO₂",   "so2"),
    ]
    theta_labels = [label for label, _ in pollutants]

    def hex_to_rgba(hex_color, alpha=0.20):
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=[1, 1, 1, 1, 1, 1],
        theta=theta_labels + [theta_labels[0]],
        mode="lines",
        line=dict(color="rgba(255,255,255,0.45)", width=1.5, dash="dash"),
        name="EU average",
        hoverinfo="skip",
    ))

    for region in selected_regions:
        row = ratios_df.loc[region]
        r_values = [float(row[col]) for _, col in pollutants]
        r_closed = r_values + [r_values[0]]
        theta_closed = theta_labels + [theta_labels[0]]

        fig.add_trace(go.Scatterpolar(
            r=r_closed,
            theta=theta_closed,
            fill="toself",
            name=region,
            line=dict(color=region_colors[region], width=2.5),
            fillcolor=hex_to_rgba(region_colors[region], 0.22),
            hovertemplate=(
                f"<b>{region}</b><br>"
                "%{theta}: %{r:.2f}× EU avg<extra></extra>"
            ),
        ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 3.6],
                gridcolor="rgba(255,255,255,0.10)",
                tickfont=dict(color="#c0c0c0", size=9),
                tickvals=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            ),
            angularaxis=dict(
                gridcolor="rgba(255,255,255,0.15)",
                tickfont=dict(color="#e8e8e8", size=13),
            ),
        ),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top", y=-0.06,
            xanchor="center", x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8e8e8", size=11),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=60, r=60, t=20, b=20),
        height=560,
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div class="radar-note">'
        'Click any legend entry to isolate a region · '
        '<b>dashed circle</b> = EU average · '
        'hover for exact values'
        '</div>',
        unsafe_allow_html=True,
    )

def slide_09_cities():
    st.markdown("""
<style>
    .content-header {
        margin: 0 0 20px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .city-takeaway {
        font-size: 0.95rem;
        color: #cfcfcf;
        text-align: center;
        margin-top: 10px;
        line-height: 1.6;
    }
    .city-takeaway b { color: #ffffff; }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>Cities: The Scale Where Policy Happens</h1>
    <p class="subtitle">One city per country — the worst-polluted city in each</p>
</div>
""", unsafe_allow_html=True)

    city_meta = pd.DataFrame([
        ("Lisbon",       "Portugal",              "Iberia"),
        ("Porto",        "Portugal",              "Iberia"),
        ("Madrid",       "Spain",                 "Iberia"),
        ("Barcelona",    "Spain",                 "Iberia"),
        ("Valencia",     "Spain",                 "Iberia"),
        ("Seville",      "Spain",                 "Iberia"),
        ("Paris",        "France",                "Central Europe"),
        ("Lyon",         "France",                "Central Europe"),
        ("Marseille",    "France",                "Central Europe"),
        ("Berlin",       "Germany",               "Central Europe"),
        ("Munich",       "Germany",               "Central Europe"),
        ("Hamburg",      "Germany",               "Central Europe"),
        ("Frankfurt",    "Germany",               "Central Europe"),
        ("Prague",       "Czechia",               "Central Europe"),
        ("Vienna",       "Austria",               "Central Europe"),
        ("Bratislava",   "Slovakia",              "Central Europe"),
        ("London",       "United Kingdom",        "Western Europe"),
        ("Manchester",   "United Kingdom",        "Western Europe"),
        ("Birmingham",   "United Kingdom",        "Western Europe"),
        ("Brussels",     "Belgium",               "Western Europe"),
        ("Antwerp",      "Belgium",               "Western Europe"),
        ("Amsterdam",    "Netherlands",           "Western Europe"),
        ("Rotterdam",    "Netherlands",           "Western Europe"),
        ("Rome",         "Italy",                 "Southern Europe"),
        ("Milan",        "Italy",                 "Southern Europe"),
        ("Naples",       "Italy",                 "Southern Europe"),
        ("Turin",        "Italy",                 "Southern Europe"),
        ("Athens",       "Greece",                "Southern Europe"),
        ("Thessaloniki", "Greece",                "Southern Europe"),
        ("Warsaw",       "Poland",                "Eastern Europe"),
        ("Krakow",       "Poland",                "Eastern Europe"),
        ("Bucharest",    "Romania",               "Eastern Europe"),
        ("Stockholm",    "Sweden",                "Nordics"),
        ("Gothenburg",   "Sweden",                "Nordics"),
        ("Helsinki",     "Finland",               "Nordics"),
        ("Oslo",         "Norway",                "Nordics"),
        ("Istanbul",     "Turkey",                "Southeastern Europe"),
        ("Ankara",       "Turkey",                "Southeastern Europe"),
        ("Izmir",        "Turkey",                "Southeastern Europe"),
        ("Sarajevo",     "Bosnia and Herzegovina","Western Balkans"),
        ("Skopje",       "North Macedonia",       "Western Balkans"),
        ("Belgrade",     "Serbia",                "Western Balkans"),
        ("Pristina",     "Kosovo",                "Western Balkans"),
    ], columns=["city", "country", "region"])

    cs = city_summary.merge(city_meta, on="city", how="left")

    cs_worst = (
        cs.sort_values("mean", ascending=False)
          .drop_duplicates(subset="country", keep="first")
          .sort_values("mean")
    )

    fig = px.bar(
        cs_worst,
        x="mean", y="city", orientation="h",
        color="region", color_discrete_map=region_colors,
        height=640,
        category_orders={"city": cs_worst["city"].tolist()[::-1]},
    )
    fig.update_traces(
        marker_line_width=0,
        hovertemplate="<b>%{y}</b><br>%{x:.2f} µg/m³<extra></extra>",
    )

    fig.add_vline(
        x=5, line_dash="dash", line_color="#d62728", line_width=1.5,
    )
    fig.add_annotation(
        x=5, xref="x",
        y=1.03, yref="paper",
        text="WHO guideline · 5 µg/m³",
        showarrow=False,
        font=dict(color="#ff6b6b", size=11),
        xanchor="left",
    )

    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="center", x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8e8e8", size=10),
        ),
        margin=dict(l=0, r=60, t=50, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ffffff"},
    )
    fig.update_xaxes(
        title="Mean PM2.5 (µg/m³)",
        gridcolor="rgba(255,255,255,0.08)",
        range=[0, 32],
    )
    fig.update_yaxes(
        title="",
        gridcolor="rgba(255,255,255,0.08)",
        tickfont=dict(size=11),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div class="city-takeaway">'
        '<b>Sarajevo (29.6)</b> is 5.4× <b>Stockholm (5.5)</b> · '
        'No city in the analysis meets the WHO annual guideline'
        '</div>',
        unsafe_allow_html=True,
    )

def slide_10_model():
    st.markdown("""
<style>
    .content-header {
        margin: 0 0 20px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .ablation-section {
        margin-top: 90px;
        padding-top: 40px;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
    }
    .ablation-header {
        margin: 0 0 24px 0;
    }
    .ablation-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .ablation-header h2 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .ablation-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>The Model: Predicting PM2.5</h1>
    <p class="subtitle">Tuned XGBoost — 71% of out-of-sample variance explained</p>
</div>
""", unsafe_allow_html=True)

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

    st.markdown("""
The model explains **71% of out-of-sample variance** — up from 21% in the baseline.
Three regional anchors (Nordics, Western Balkans, Iberia) plus weather features drive the predictions.
Boundary layer height entered the top 6, validating the physics-first approach.
    """)

    # ------------------------------------------------------------------
    # ABLATION — below the fold
    # ------------------------------------------------------------------
    st.markdown("""
<div class="ablation-section">
    <div class="ablation-header">
        <div class="accent"></div>
        <h2>Is the model predictive — or just descriptive?</h2>
        <p class="subtitle">Removing region labels barely changes anything. Removing coordinates breaks it.</p>
    </div>
</div>
""", unsafe_allow_html=True)

    ablation_df = pd.DataFrame([
        {"Variant": "Production\n(with region)",       "R²": 0.7098},
        {"Variant": "No region\n(coordinates kept)",   "R²": 0.7072},
        {"Variant": "No region,\nno coordinates",      "R²": 0.3848},
    ])

    fig_abl = px.bar(
        ablation_df,
        x="Variant", y="R²",
        text="R²",
        height=360,
        color="Variant",
        color_discrete_map={
            "Production\n(with region)":     "#17becf",
            "No region\n(coordinates kept)": "#17becf",
            "No region,\nno coordinates":    "#d62728",
        },
    )
    fig_abl.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside",
        marker_line_width=0,
    )
    fig_abl.update_layout(
        showlegend=False,
        margin=dict(l=0, r=20, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ffffff"},
    )
    fig_abl.update_xaxes(title="", gridcolor="rgba(255,255,255,0.05)")
    fig_abl.update_yaxes(
        title="Test R²",
        range=[0, 0.85],
        gridcolor="rgba(255,255,255,0.08)",
    )
    st.plotly_chart(fig_abl, use_container_width=True)

    st.markdown("""
Removing region labels changes R² by **0.003 — noise**. Removing coordinates
collapses it by **0.325**. The model learns continuous geographic structure,
not regional averages — it is genuinely predictive for a known location.
    """)

def slide_11_limits():
    st.markdown("""
<style>
    .content-header {
        margin: 0 0 30px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .limits-column h3 {
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0 0 18px 0;
        letter-spacing: 0.01em;
    }
    .limits-list {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    .limits-list li {
        display: flex;
        align-items: flex-start;
        margin: 0 0 16px 0;
        padding-left: 2px;
        font-size: 0.95rem;
        line-height: 1.55;
        color: #cfcfcf;
    }
    .limits-list .num {
        display: inline-block;
        width: 22px;
        flex-shrink: 0;
        color: #999;
        font-weight: 600;
        font-size: 0.85rem;
        padding-top: 2px;
    }
    .limits-list .text { flex: 1; }
    .limits-list .text b { color: #ffffff; }
    .closing-note {
        margin-top: 40px;
        padding: 18px 24px;
        background: rgba(255, 255, 255, 0.04);
        border-left: 4px solid #17becf;
        border-radius: 4px;
        font-size: 0.95rem;
        color: #cfcfcf;
        line-height: 1.6;
        text-align: center;
    }
    .closing-note b { color: #ffffff; }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>Know the Limits</h1>
    <p class="subtitle">What this analysis can and cannot do — and where the next data layer begins</p>
</div>
""", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("""
<div class="limits-column">
    <h3 style="color:#d62728;">Current limits</h3>
    <ul class="limits-list">
        <li>
            <span class="num">01</span>
            <span class="text"><b>Monthly averages smooth daily spikes.</b> Temperature inversions, dust episodes and wildfire smoke are averaged away.</span>
        </li>
        <li>
            <span class="num">02</span>
            <span class="text"><b>Extreme events are underestimated.</b> The model under-predicts the worst pollution by ~5.3 µg/m³ on average.</span>
        </li>
        <li>
            <span class="num">03</span>
            <span class="text"><b>Station mix and sample size vary by region.</b> Iberia has 27% industrial stations; Eastern Europe has 86% background.</span>
        </li>
        <li>
            <span class="num">04</span>
            <span class="text"><b>Feature importance is not causation.</b> The model finds associations — not what would happen if we intervened.</span>
        </li>
    </ul>
</div>
""", unsafe_allow_html=True)

    with col_right:
        st.markdown("""
<div class="limits-column">
    <h3 style="color:#2ca02c;">Next data layer</h3>
    <ul class="limits-list">
        <li>
            <span class="num">01</span>
            <span class="text"><b>Hourly meteorology.</b> Daily inversions drive daily spikes — monthly data can't see them.</span>
        </li>
        <li>
            <span class="num">02</span>
            <span class="text"><b>Emission inventories.</b> Actual traffic, industry and heating activity — instead of location as a proxy.</span>
        </li>
        <li>
            <span class="num">03</span>
            <span class="text"><b>Satellite aerosol data.</b> MODIS or Sentinel-5P for continuous coverage beyond the station network.</span>
        </li>
        <li>
            <span class="num">04</span>
            <span class="text"><b>Wildfire and dust records.</b> The missing driver behind Iberian summer spikes and Balkan coal events.</span>
        </li>
    </ul>
</div>
""", unsafe_allow_html=True)

    st.markdown(
        '<div class="closing-note">'
        'The analysis is <b>decision support</b> — not causal proof. '
        'Every finding in this deck is a pattern in the data, not a guarantee about the future.'
        '</div>',
        unsafe_allow_html=True,
    )

def slide_12_recommendations():
    st.markdown("""
<style>
    .content-header {
        margin: 0 0 30px 0;
    }
    .content-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .content-header h1 {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .content-header .subtitle {
        font-size: 1.05rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .rec-table {
        width: 100%;
        border-collapse: collapse;
        margin: 0 0 30px 0;
    }
    .rec-table th {
        text-align: left;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #c0c0c0;
        padding: 8px 14px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .rec-table td {
        padding: 14px;
        font-size: 0.92rem;
        color: #cfcfcf;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        vertical-align: top;
        line-height: 1.5;
    }
    .rec-table td.region {
        font-weight: 700;
        white-space: nowrap;
    }
    .rec-table td.evidence {
        color: #c0c0c0;
        font-size: 0.85rem;
    }
    .rec-table td.timing {
        color: #ffc107;
        font-size: 0.85rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .decision-support {
        margin-top: 10px;
        padding: 18px 24px;
        background: rgba(255, 255, 255, 0.04);
        border-left: 4px solid #17becf;
        border-radius: 4px;
        font-size: 0.95rem;
        color: #cfcfcf;
        line-height: 1.6;
    }
    .decision-support b { color: #ffffff; }
    .thank-you {
        text-align: center;
        margin: 44px 0 20px 0;
        font-size: 1.8rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        color: #ffffff;
    }
</style>
<div class="content-header">
    <div class="accent"></div>
    <h1>Different Priorities, One Continent</h1>
    <p class="subtitle">A region-specific playbook grounded in the evidence</p>
</div>
""", unsafe_allow_html=True)

    recs = [
        ("Western Balkans",      "#e377c2", "Coal phase-out for residential heating and power",           "SO₂ = 3.5× EU average",           "Nov–Feb · peak Jan"),
        ("Southeastern Europe",  "#8c564b", "Coal transition + traffic controls, dust-aware monitoring",   "PM10/PM2.5 spike · NO₂ elevated", "Nov–Jan · peak Nov"),
        ("Eastern Europe",       "#d62728", "Residential heating and coal — winter episodes",              "Temperature dominates",           "Dec–Feb · peak Jan"),
        ("Southern Europe",      "#17becf", "Traffic + heating standards — winter peaks",                  "Winter PM2.5 spikes",             "Dec–Feb · peak Dec"),
        ("Central Europe",       "#1f77b4", "Traffic + heating standards — moderate winter profile",       "Winter peaks from heating",       "Dec–Feb · peak Feb"),
        ("Western Europe",       "#9467bd", "Traffic electrification — monitor the spring peak",           "NO₂ elevated · spring plateau",   "Mar–Apr · April plateau"),
        ("Iberia",               "#ff7f0e", "Local-source controls + Saharan dust preparation",            "PM10/PM2.5 > 2.0 · O₃ elevated",  "Jun–Aug · summer dust"),
        ("Nordics",              "#2ca02c", "Preserve the low baseline — address road-dust episodes",      "Already cleanest",                "April · road-dust spike"),
    ]

    rows_html = ""
    for region, color, action, evidence, timing in recs:
        rows_html += (
            f'<tr>'
            f'<td class="region" style="color:{color};">{region}</td>'
            f'<td>{action}</td>'
            f'<td class="timing">{timing}</td>'
            f'<td class="evidence">{evidence}</td>'
            f'</tr>'
        )

    st.markdown(
        f'<table class="rec-table">'
        f'<thead><tr>'
        f'<th>Region</th><th>Priority intervention</th><th>Watch window</th><th>Evidence</th>'
        f'</tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        f'</table>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="decision-support">'
        'Use the model to test <b>location and weather scenarios</b> — '
        'not to replace emissions inventories. The model guides decisions; it does not remove uncertainty.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="thank-you">Thank you — questions?</div>', unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_b:
        if st.button("🔎 Explore the full dashboard", use_container_width=True):
            st.session_state.mode = "explorer"
            st.rerun()

# ===========================================================================
# PRESENTATION NAV
# ===========================================================================

def presentation_nav():
    with st.container(key="pres_nav"):
        col1, col2 = st.columns(2)
        with col1:
            if st.button("←", key="nav_back",
                         disabled=st.session_state.slide == 1,
                         use_container_width=True):
                st.session_state.slide -= 1
                st.rerun()
        with col2:
            if st.button("→", key="nav_next",
                         disabled=st.session_state.slide == 12,
                         use_container_width=True):
                st.session_state.slide += 1
                st.rerun()

        st.markdown(
            f'<div style="text-align:center;color:#888;font-size:0.78rem;'
            f'margin-top:8px;letter-spacing:0.05em;">'
            f'{st.session_state.slide} / 12</div>',
            unsafe_allow_html=True,
        )

# ===========================================================================
# EXPLORER MODE
# ===========================================================================

def tab_prediction():
    st.markdown("""
<style>
    .pred-header {
        margin: 0 0 24px 0;
    }
    .pred-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .pred-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .pred-header .subtitle {
        font-size: 1rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .pred-note {
        font-size: 0.85rem;
        color: #c0c0c0;
        line-height: 1.6;
        padding: 14px 20px;
        background: rgba(255, 255, 255, 0.04);
        border-left: 3px solid #17becf;
        border-radius: 4px;
        margin-top: 16px;
    }
    .pred-note b { color: #ffffff; }
    .hist-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 22px;
    }
    .hist-table th {
        text-align: left;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #c0c0c0;
        padding: 8px 14px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .hist-table td {
        padding: 14px;
        font-size: 0.92rem;
        color: #cfcfcf;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        vertical-align: middle;
    }
    .hist-table td.city {
        font-weight: 700;
        color: #ffffff;
    }
    .hist-table td.num {
        font-family: 'SF Mono', 'Consolas', monospace;
        font-weight: 600;
        color: #17becf;
    }
</style>
<div class="pred-header">
    <div class="accent"></div>
    <h1>Compare Two Cities</h1>
    <p class="subtitle">Pick two cities and a month — see how the model estimates PM2.5, and how it compares to the historical average.</p>
</div>
""", unsafe_allow_html=True)

    # City → region mapping (12 cities spanning the range, worst → cleanest)
    city_to_region = [
        ("Sarajevo",  "Western Balkans"),
        ("Skopje",    "Western Balkans"),
        ("Krakow",    "Eastern Europe"),
        ("Istanbul",  "Southeastern Europe"),
        ("Naples",    "Southern Europe"),
        ("Athens",    "Southern Europe"),
        ("Paris",     "Central Europe"),
        ("Berlin",    "Central Europe"),
        ("Madrid",    "Iberia"),
        ("London",    "Western Europe"),
        ("Oslo",      "Nordics"),
        ("Stockholm", "Nordics"),
    ]
    city_names = [c[0] for c in city_to_region]
    city_lookup = dict(city_to_region)

    # Historical averages per city per month (from df_full, via station mapping)
    @st.cache_data
    def compute_city_history(_df):
        from sklearn.neighbors import NearestNeighbors
        meta = _df[["station_id", "latitude", "longitude"]].drop_duplicates()
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(major_cities[["lat", "lon"]].values)
        dist, idx = nn.kneighbors(meta[["latitude", "longitude"]].values)
        meta["city"] = major_cities.iloc[idx.flatten()]["city"].values
        meta["distance_km"] = dist.flatten() * 111
        merged = _df.merge(meta[["station_id", "city", "distance_km"]],
                           on="station_id", how="left")
        merged = merged[merged["distance_km"] <= 50]
        hist = merged.groupby(["city", "month"])["pm25"].mean()
        return hist

    city_history = compute_city_history(df_full)

    # Month-to-temperature rule
    def month_to_temp(month):
        if month in (12, 1, 2):
            return "Cold"
        if month in (6, 7, 8):
            return "Warm"
        return "Typical"

    month_names = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]

    # ---- Inputs ----
    col_a, col_b = st.columns(2)
    with col_a:
        city_a = st.selectbox("City A", city_names, index=0, key="pred_city_a")
    with col_b:
        city_b = st.selectbox("City B", city_names, index=11, key="pred_city_b")

    month = st.slider("Month", 1, 12, 1, key="pred_month",
                      format="%d")
    st.markdown(
        f'<div style="font-size:0.85rem;color:#c0c0c0;margin-top:-6px;">'
        f'<b style="color:#fff;">{month_names[month-1]}</b></div>',
        unsafe_allow_html=True,
    )

    temp_level = month_to_temp(month)

    # ---- Predictions ----
    pred_a = predict_scenario(city_lookup[city_a], "background", month, temp_level)
    pred_b = predict_scenario(city_lookup[city_b], "background", month, temp_level)

    st.markdown("---")

    col_ma, col_mb, col_diff = st.columns(3)
    col_ma.metric(f"{city_a}", f"{pred_a:.1f} µg/m³")
    col_mb.metric(f"{city_b}", f"{pred_b:.1f} µg/m³")
    diff = pred_b - pred_a
    diff_pct = (diff / pred_a) * 100 if pred_a > 0 else 0
    col_diff.metric("Difference (B − A)", f"{diff:+.1f} µg/m³", f"{diff_pct:+.0f}%")

    # ---- Historical comparison ----
    st.markdown("##### How does the model compare to history?")
    try:
        hist_a = city_history.loc[(city_a, month)]
        hist_b = city_history.loc[(city_b, month)]
    except KeyError:
        hist_a = float("nan")
        hist_b = float("nan")

    st.markdown(f"""
<table class="hist-table">
  <thead>
    <tr>
      <th>City</th>
      <th>Model prediction</th>
      <th>Historical average · {month_names[month-1]}</th>
      <th>Difference</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="city">{city_a}</td>
      <td class="num">{pred_a:.1f}</td>
      <td class="num">{hist_a:.1f}</td>
      <td>{pred_a - hist_a:+.1f}</td>
    </tr>
    <tr>
      <td class="city">{city_b}</td>
      <td class="num">{pred_b:.1f}</td>
      <td class="num">{hist_b:.1f}</td>
      <td>{pred_b - hist_b:+.1f}</td>
    </tr>
  </tbody>
</table>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="pred-note">
    <b>What this does:</b> the model predicts monthly PM2.5 for a <i>background</i> monitoring
    station in each city's region, given the month and typical season temperatures.
    The "historical average" is what the actual data shows for that city and month,
    across all years. If the two numbers are close, the model is capturing the pattern.
    The model underestimates the most extreme winter events by ~5 µg/m³ — a known
    limitation, not a mistake.
</div>
""", unsafe_allow_html=True)

def tab_where(df, df_full):
    st.markdown("""
<style>
    .tab-header {
        margin: 0 0 24px 0;
    }
    .tab-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>Where Is the Problem Worst?</h1>
    <p class="subtitle">Regional, country, city, and station-level views. All sections respect the sidebar filters.</p>
</div>
""", unsafe_allow_html=True)

    # ---- Section 1: Regional comparison ----
    with st.expander("Regional comparison", expanded=True):
        region_means = df.groupby("region")["pm25"].mean().sort_values(ascending=False)

        if len(region_means) >= 2:
            col1, col2, col3 = st.columns(3)
            col1.metric("Dirtiest", region_means.index[0], f"{region_means.iloc[0]:.2f} µg/m³")
            col2.metric("Cleanest", region_means.index[-1], f"{region_means.iloc[-1]:.2f} µg/m³")
            col3.metric("Spread", f"{region_means.iloc[0]/region_means.iloc[-1]:.1f}×")
            st.markdown("<br>", unsafe_allow_html=True)

        bar_df = region_means.reset_index()
        bar_df.columns = ["Region", "PM2.5"]
        fig = px.bar(bar_df.sort_values("PM2.5"), x="PM2.5", y="Region",
                     orientation="h", color="Region",
                     color_discrete_map=region_colors,
                     text="PM2.5", height=400)
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.add_vline(x=5, line_dash="dash", line_color="#d62728", line_width=1.5)
        fig.add_annotation(x=5, xref="x", y=1.06, yref="paper",
                           text="WHO · 5 µg/m³", showarrow=False,
                           font=dict(color="#ff6b6b", size=11), xanchor="left")
        fig.update_layout(showlegend=False,
                          margin=dict(l=0, r=60, t=40, b=0),
                          paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)",
                          font={"color": "#ffffff"})
        fig.update_xaxes(title="Mean PM2.5 (µg/m³)",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

    # ---- Section 2: Monitoring network map ----
    with st.expander("Monitoring network map", expanded=False):
        station_avg = (df.groupby(["station_id", "region", "latitude", "longitude"])
                       .agg(avg_pm25=("pm25", "mean")).reset_index())
        fig_map = px.scatter_map(
            station_avg, lat="latitude", lon="longitude",
            color="avg_pm25", size="avg_pm25",
            color_continuous_scale="RdYlGn_r", size_max=12,
            zoom=3, center={"lat": 50, "lon": 12},
            map_style="carto-positron", height=520,
        )
        fig_map.update_coloraxes(cmin=5, cmax=22)
        st.plotly_chart(fig_map, use_container_width=True)

    # ---- Section 3: Country ranking ----
    with st.expander("Country ranking", expanded=False):
        country_means = (df.groupby(["country", "region"])["pm25"]
                         .mean().round(2).reset_index()
                         .sort_values("pm25"))

        fig = px.bar(country_means, x="pm25", y="country", orientation="h",
                     color="region", color_discrete_map=region_colors,
                     text="pm25", height=650)
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.add_vline(x=5, line_dash="dash", line_color="#d62728", line_width=1.5)
        fig.update_layout(
            margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )
        fig.update_xaxes(title="Mean PM2.5 (µg/m³)",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

    # ---- Section 4: City ranking ----
    with st.expander("City ranking", expanded=False):
        station_city_map = get_station_city_map(df_full)
        df_city = df.merge(station_city_map, on="station_id", how="left")
        df_city = df_city[df_city["distance_km"] <= 50]

        city_counts = df_city.groupby("city")["station_id"].nunique()
        valid_cities = city_counts[city_counts >= 3].index
        df_city = df_city[df_city["city"].isin(valid_cities)]

        filtered_city = (df_city.groupby("city")["pm25"]
                         .mean().round(2).reset_index())
        filtered_city.columns = ["city", "mean"]

        view = st.radio(
            "View",
            ["One per country (worst-polluted)", "All cities"],
            horizontal=True, key="city_view",
            label_visibility="collapsed",
        )

        if view == "One per country (worst-polluted)":
            filtered_city["country"] = filtered_city["city"].map(city_country)
            filtered_city = filtered_city.dropna(subset=["country"])
            filtered_city = (filtered_city.sort_values("mean", ascending=False)
                             .drop_duplicates(subset="country", keep="first")
                             .sort_values("mean"))
        else:
            filtered_city = filtered_city.sort_values("mean")

        fig = px.bar(filtered_city, x="mean", y="city", orientation="h",
                     height=max(450, len(filtered_city) * 22))
        fig.update_traces(
            marker_color="steelblue",
            hovertemplate="<b>%{y}</b><br>%{x:.2f} µg/m³<extra></extra>",
        )
        fig.add_vline(x=5, line_dash="dash", line_color="#d62728", line_width=1.5)
        fig.update_layout(margin=dict(l=0, r=60, t=10, b=0),
                          paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)",
                          font={"color": "#ffffff"})
        fig.update_xaxes(title="Mean PM2.5 (µg/m³)",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)",
                         tickfont=dict(size=11))
        st.plotly_chart(fig, use_container_width=True)

    # ---- Section 5: Station type breakdown ----
    with st.expander("Station type breakdown", expanded=False):
        stype = df.groupby(["region", "station_type"])["pm25"].mean().reset_index()
        stype.columns = ["Region", "Station Type", "PM2.5"]

        fig = px.bar(stype, x="Station Type", y="PM2.5", color="Region",
                     barmode="group", color_discrete_map=region_colors,
                     height=450)
        fig.update_layout(
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )
        fig.update_xaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="Mean PM2.5 (µg/m³)",
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

def tab_when(df, df_full):
    st.markdown("""
<style>
    .tab-header {
        margin: 0 0 24px 0;
    }
    .tab-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .when-note {
        font-size: 0.88rem;
        color: #c0c0c0;
        line-height: 1.7;
        margin-top: 14px;
    }
    .when-note b { color: #ffffff; }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>When Does It Peak?</h1>
    <p class="subtitle">Five distinct seasonal regimes — no single European calendar.</p>
</div>
""", unsafe_allow_html=True)

    # ---- Section 1: Seasonal curves by region ----
    with st.expander("Seasonal curves by region", expanded=True):
        seasonal = df.groupby(["region", "month"])["pm25"].mean().reset_index()
        seasonal.columns = ["Region", "Month", "PM2.5"]

        fig = px.line(seasonal, x="Month", y="PM2.5", color="Region",
                      markers=True, color_discrete_map=region_colors,
                      height=440)
        fig.update_layout(
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )
        fig.update_xaxes(dtick=1, title="Month",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="PM2.5 (µg/m³)",
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="when-note">
<b>Extreme winter peaks:</b> Western Balkans (Jan 52), Turkey (Nov 31), Poland (Jan 31) — coal-driven<br>
<b>Moderate winter:</b> Central and Southern Europe — heating + traffic<br>
<b>Flatter Mediterranean:</b> Iberia — summer dust signature<br>
<b>Winter–spring plateau:</b> Western Europe — heating-independent baseline<br>
<b>Low &amp; stable:</b> Nordics — 5–8 µg/m³ year-round
</div>
""", unsafe_allow_html=True)

    # ---- Section 2: Monthly distribution (boxplot) ----
    with st.expander("Monthly distribution", expanded=False):
        fig = px.box(df, x="month", y="pm25", color="month",
                     color_discrete_sequence=px.colors.sequential.Viridis,
                     height=440)
        fig.update_layout(
            showlegend=False,
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(dtick=1, title="Month",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="PM2.5 (µg/m³)", range=[0, 60],
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

    # ---- Section 3: UK seasonal pattern ----
    with st.expander("UK seasonal pattern — the outlier", expanded=False):
        uk = df_full[df_full["country"] == "GB"].copy()
        ce = df_full[df_full["region"] == "Central Europe"].copy()

        if len(uk) == 0:
            st.info("No UK data in the current filter range.")
        else:
            uk_monthly = uk.groupby("month")["pm25"].mean().round(2)
            ce_monthly = ce.groupby("month")["pm25"].mean().round(2)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=uk_monthly.index, y=uk_monthly.values,
                mode="lines+markers", name="UK (Western Europe)",
                line=dict(color="#9467bd", width=2.5),
            ))
            fig.add_trace(go.Scatter(
                x=ce_monthly.index, y=ce_monthly.values,
                mode="lines+markers", name="Central Europe",
                line=dict(color="#1f77b4", width=2.5),
            ))
            fig.update_layout(
                height=400,
                margin=dict(l=0, r=20, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#ffffff"},
                legend=dict(orientation="h", yanchor="bottom", y=1.02,
                            xanchor="center", x=0.5,
                            bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
            )
            fig.update_xaxes(dtick=1, title="Month",
                             gridcolor="rgba(255,255,255,0.08)")
            fig.update_yaxes(title="PM2.5 (µg/m³)",
                             gridcolor="rgba(255,255,255,0.08)")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("""
<div class="when-note">
The UK has a <b>flat winter–spring plateau</b> — Central Europe drops sharply
from March to April as heating season ends, while the UK stays flat until May.
<br><br>
<b>Why:</b> the UK's pollution is heating-independent — traffic-dominated and
weather-driven. Continental Europe's winter peak comes from residential heating.
<br><br>
<b>Note:</b> 2020–2021 are missing from the UK data (post-Brexit EEA reporting gap).
Belgium and the Netherlands provide continuous coverage for Western Europe.
</div>
""", unsafe_allow_html=True)

    # ---- Section 4: Year-over-year trend ----
    with st.expander("Year-over-year trend", expanded=False):
        yearly = df.groupby(["region", "year"])["pm25"].mean().reset_index()
        yearly.columns = ["Region", "Year", "PM2.5"]

        fig = px.line(yearly, x="Year", y="PM2.5", color="Region",
                      markers=True, color_discrete_map=region_colors,
                      height=420)
        fig.update_layout(
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )
        fig.update_xaxes(dtick=1, title="Year",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="PM2.5 (µg/m³)",
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

def tab_chemistry(df_full):
    import pandas as pd
    from pathlib import Path
    import plotly.graph_objects as go

    st.markdown("""
<style>
    .tab-header {
        margin: 0 0 24px 0;
    }
    .tab-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .chem-note {
        font-size: 0.88rem;
        color: #c0c0c0;
        line-height: 1.7;
        margin-top: 14px;
    }
    .chem-note b { color: #ffffff; }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>What's in the Air?</h1>
    <p class="subtitle">Five pollutants, eight regions — each with its own chemical signature.</p>
</div>
""", unsafe_allow_html=True)

    # Load pollutant data ONCE — used by sections 3 and 4
    @st.cache_data
    def load_pollutants():
        return pd.read_sql(
            "SELECT region, pm25, pm10, no2, o3, so2, month FROM pm25_monthly_ext",
            get_engine(),
        )

    df_pol = load_pollutants()

    # ---- Section 1: Interactive radar ----
    with st.expander("Regional chemical fingerprints (radar)", expanded=True):
        csv_path = Path("app_data/radar_ratios.csv")
        if not csv_path.exists():
            st.warning("Radar data not found at app_data/radar_ratios.csv")
        else:
            ratios_df = pd.read_csv(csv_path).set_index("region")

            selected_regions = [
                "Nordics", "Western Balkans", "Southeastern Europe",
                "Iberia", "Western Europe",
            ]

            pollutants = [
                ("PM2.5", "pm25"),
                ("PM10",  "pm10"),
                ("NO₂",   "no2"),
                ("O₃",    "o3"),
                ("SO₂",   "so2"),
            ]
            theta_labels = [label for label, _ in pollutants]

            def hex_to_rgba(hex_color, alpha=0.20):
                h = hex_color.lstrip("#")
                r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                return f"rgba({r},{g},{b},{alpha})"

            fig = go.Figure()

            fig.add_trace(go.Scatterpolar(
                r=[1, 1, 1, 1, 1, 1],
                theta=theta_labels + [theta_labels[0]],
                mode="lines",
                line=dict(color="rgba(255,255,255,0.45)", width=1.5, dash="dash"),
                name="EU average",
                hoverinfo="skip",
            ))

            for region in selected_regions:
                if region not in ratios_df.index:
                    continue
                row = ratios_df.loc[region]
                r_values = [float(row[col]) for _, col in pollutants]
                r_closed = r_values + [r_values[0]]
                theta_closed = theta_labels + [theta_labels[0]]

                fig.add_trace(go.Scatterpolar(
                    r=r_closed, theta=theta_closed,
                    fill="toself", name=region,
                    line=dict(color=region_colors[region], width=2.5),
                    fillcolor=hex_to_rgba(region_colors[region], 0.22),
                    hovertemplate=(
                        f"<b>{region}</b><br>"
                        "%{theta}: %{r:.2f}× EU avg<extra></extra>"
                    ),
                ))

            fig.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(
                        visible=True, range=[0, 3.6],
                        gridcolor="rgba(255,255,255,0.10)",
                        tickfont=dict(color="#c0c0c0", size=9),
                        tickvals=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
                    ),
                    angularaxis=dict(
                        gridcolor="rgba(255,255,255,0.15)",
                        tickfont=dict(color="#e8e8e8", size=13),
                    ),
                ),
                showlegend=True,
                legend=dict(orientation="h", yanchor="top", y=-0.06,
                            xanchor="center", x=0.5,
                            bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#e8e8e8", size=11)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=60, r=60, t=20, b=20),
                height=520,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("""
<div class="chem-note">
<b>Western Balkans</b> — the coal signature. SO₂ at 3.49× the EU average.<br>
<b>Southeastern Europe (TR)</b> — coal, traffic, and coarse dust combined.<br>
<b>Iberia</b> — the only region where ozone runs above the EU average.<br>
<b>Western Europe</b> — traffic-dominant. NO₂ elevated, SO₂ low.<br>
<b>Nordics</b> — clean across all pollutants. SO₂ at just 0.16×.
</div>
""", unsafe_allow_html=True)

        # ---- Section 2: Dust ratio ----
    with st.expander("Dust fingerprint (PM10/PM2.5 ratio)", expanded=False):
        df_dust = df_pol.dropna(subset=["pm10", "pm25"]).copy()
        df_dust["dust_ratio"] = df_dust["pm10"] / df_dust["pm25"].replace(0, float("nan"))

        # ---- Monthly chart ----
        st.markdown("###### Monthly pattern")
        dust = (df_dust.groupby(["region", "month"])["dust_ratio"]
                .mean().round(2).reset_index())
        dust.columns = ["Region", "Month", "Ratio"]

        fig = px.line(dust, x="Month", y="Ratio", color="Region",
                      markers=True, color_discrete_map=region_colors,
                      height=420)
        fig.add_hline(y=2.0, line_dash="dash", line_color="#d62728",
                      line_width=1.5,
                      annotation_text="Dust threshold (2.0)",
                      annotation_position="bottom right",
                      annotation_font_color="#ff6b6b",
                      annotation_font_size=11)
        fig.update_layout(
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )
        fig.update_xaxes(dtick=1, title="Month",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="PM10 / PM2.5 ratio",
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        # ---- Annual bar chart ----
        st.markdown("###### Annual average — which regions cross the threshold?")
        annual = (df_dust.groupby("region")["dust_ratio"]
                  .mean().round(2).sort_values(ascending=True).reset_index())
        annual.columns = ["Region", "Ratio"]

        fig_ann = px.bar(annual, x="Ratio", y="Region", orientation="h",
                         height=380, text="Ratio",
                         color="Ratio",
                         color_continuous_scale=["#1f77b4", "#1f77b4", "#d62728", "#d62728"],
                         range_color=[1.4, 2.6])
        fig_ann.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
        )
        fig_ann.add_vline(x=2.0, line_dash="dash", line_color="#d62728",
                          line_width=1.5)
        fig_ann.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig_ann.update_xaxes(title="Annual PM10 / PM2.5 ratio",
                             range=[0, annual["Ratio"].max() * 1.18],
                             gridcolor="rgba(255,255,255,0.08)")
        fig_ann.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig_ann, use_container_width=True)

        # ---- Note ----
        st.markdown("""
<div class="chem-note">
<b>Three regions cross the 2.0 threshold in most months:</b><br>
&nbsp;&nbsp;• <b>Nordics</b> — peaks at <b>3.63 in April</b> (spring road dust). Annual average: 2.29.<br>
&nbsp;&nbsp;• <b>Southeastern Europe (TR)</b> — peaks at <b>3.05 in September</b>. Above 2.0 in 11 of 12 months. Annual average: 2.58.<br>
&nbsp;&nbsp;• <b>Iberia</b> — peaks at <b>2.32 in August</b> (Saharan dust). Annual average: 2.06.<br><br>
<b>Western Balkans stays below 2.0 in every month</b> — the fingerprint of
fine-particle <b>coal combustion</b>, not dust. High PM2.5 with a low dust ratio
is the opposite signature of the Nordics.
</div>
""", unsafe_allow_html=True)

    # ---- Section 3: Single-pollutant breakdowns ----
    with st.expander("Single-pollutant profiles (SO₂, NO₂, O₃)", expanded=False):
        col1, col2, col3 = st.columns(3)

        def single_pollutant_chart(container, col_name, title, color, threshold=None):
            with container:
                st.markdown(f"###### {title}")
                subset = df_pol.dropna(subset=[col_name])
                means = (subset.groupby("region")[col_name]
                         .mean().round(1).sort_values(ascending=True).reset_index())

                # Extra headroom on the x-axis so labels don't clip
                x_max = means[col_name].max() * 1.25

                fig = px.bar(means, x=col_name, y="region", orientation="h",
                             height=340, text=col_name)
                fig.update_traces(marker_color=color,
                                  texttemplate="%{text:.1f}",
                                  textposition="outside",
                                  cliponaxis=False)
                if threshold:
                    fig.add_vline(x=threshold, line_dash="dash",
                                  line_color="#d62728", line_width=1.2)
                fig.update_layout(
                    showlegend=False,
                    margin=dict(l=0, r=40, t=10, b=0),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#ffffff"},
                )
                fig.update_xaxes(title=f"Mean {col_name.upper()} (µg/m³)",
                                 range=[0, x_max],
                                 gridcolor="rgba(255,255,255,0.08)")
                fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)",
                                 tickfont=dict(size=10))
                st.plotly_chart(fig, use_container_width=True)

        single_pollutant_chart(col1, "so2", "SO₂ — coal marker", "#9467bd", threshold=20)
        single_pollutant_chart(col2, "no2", "NO₂ — traffic marker", "#17becf")
        single_pollutant_chart(col3, "o3",  "O₃ — ozone", "#2ca02c")

        st.markdown("""
<div class="chem-note">
<b>SO₂</b> varies 22× across Europe — the largest spread of any pollutant. Western Balkans at 19.3 µg/m³, Nordics at 0.9.<br>
<b>NO₂</b> — the surprise: Turkey leads (36.7), not the Western Balkans. The Balkans' problem is coal, not traffic.<br>
<b>O₃</b> — runs the <i>opposite</i> way. Southern Europe and Iberia (sunniest) have the highest ozone. It's a summer pollutant.
</div>
""", unsafe_allow_html=True)

    # ---- Section 4: Full chemical fingerprint heatmap ----
    with st.expander("Full chemical fingerprint (all 8 regions)", expanded=False):
        pollutants_list = ["pm25", "pm10", "no2", "o3", "so2"]
        regional_poll = df_pol.groupby("region")[pollutants_list].mean().round(2)
        eu_mean = df_pol[pollutants_list].mean()
        normalized = (regional_poll / eu_mean).round(2)

        fig = px.imshow(normalized, text_auto=".2f",
                        color_continuous_scale="RdBu_r",
                        color_continuous_midpoint=1.0, aspect="auto",
                        height=420)
        fig.update_layout(
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="chem-note">
Values are ratios to the European average (1.0 = equal to the mean).
Same word — "pollution" — different sources everywhere. Coal in the Balkans,
dust in Iberia, traffic in Western Europe.
</div>
""", unsafe_allow_html=True)

def tab_physics(df_full):
    import pandas as pd
    from scipy import stats
    import plotly.graph_objects as go

    st.markdown("""
<style>
    .tab-header {
        margin: 0 0 24px 0;
    }
    .tab-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .phys-note {
        font-size: 0.88rem;
        color: #c0c0c0;
        line-height: 1.7;
        margin-top: 14px;
    }
    .phys-note b { color: #ffffff; }
    .causal-chain {
        font-size: 0.92rem;
        color: #e0e0e0;
        line-height: 1.8;
        padding: 18px 24px;
        background: rgba(255, 255, 255, 0.04);
        border-left: 4px solid #ffc107;
        border-radius: 4px;
        margin-top: 14px;
    }
    .causal-chain b { color: #ffffff; }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>Why Is It Worst There?</h1>
    <p class="subtitle">The weather and physics behind the pollution patterns.</p>
</div>
""", unsafe_allow_html=True)

    @st.cache_data
    def load_weather():
        return pd.read_sql(
            "SELECT region, month, year, pm25, temp_mean, blh_mean, wind_mean, "
            "precip_sum, pressure_mean FROM pm25_with_weather_ext",
            get_engine(),
        )

    df_w = load_weather()

    # ---- Section 1: Seasonal weather patterns ----
    with st.expander("Seasonal weather patterns", expanded=True):
        seasonal_weather = df_w.groupby("month")[
            ["temp_mean", "blh_mean", "wind_mean", "precip_sum"]
        ].mean().round(2)

        col1, col2 = st.columns(2)

        def mini_line(container, col_name, title, color, ylabel):
            with container:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=seasonal_weather.index,
                    y=seasonal_weather[col_name].values,
                    mode="lines+markers",
                    line=dict(color=color, width=2.5),
                    marker=dict(size=8),
                ))
                fig.update_layout(
                    title=dict(text=title, font=dict(size=13)),
                    height=260,
                    margin=dict(l=0, r=20, t=40, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#ffffff"},
                )
                fig.update_xaxes(dtick=1, gridcolor="rgba(255,255,255,0.08)")
                fig.update_yaxes(title=ylabel,
                                 gridcolor="rgba(255,255,255,0.08)")
                st.plotly_chart(fig, use_container_width=True)

        mini_line(col1, "temp_mean", "Temperature by month", "#d62728", "°C")
        mini_line(col1, "wind_mean", "Wind speed by month", "#17becf", "m/s")
        mini_line(col2, "blh_mean", "Boundary layer height by month", "#2ca02c", "m")
        mini_line(col2, "precip_sum", "Precipitation by month", "#9467bd", "mm")

        st.markdown("""
<div class="phys-note">
Temperature peaks in July (20.6 °C), troughs in January (3.3 °C). Boundary layer
height follows the same shape — peaks at 676 m in July, drops to 427 m in December.
Precipitation and wind peak in winter.<br><br>
<b>Notice:</b> PM2.5 peaks in winter — exactly when temperature and BLH are at
their lowest. That's not coincidence — it's physics.
</div>
""", unsafe_allow_html=True)

    # ---- Section 2: BLH decile analysis ----
    with st.expander("Boundary layer height — the physical mechanism", expanded=False):
        df_blh = df_w.dropna(subset=["blh_mean", "pm25"]).copy()
        df_blh["blh_bin"] = pd.qcut(df_blh["blh_mean"], q=10,
                                    duplicates="drop", labels=False)

        blh_analysis = (df_blh.groupby("blh_bin")["pm25"]
                        .agg(["count", "mean"]).reset_index())
        blh_analysis.columns = ["Decile", "n", "PM2.5"]
        blh_analysis["PM2.5"] = blh_analysis["PM2.5"].round(2)
        blh_analysis["Decile"] = blh_analysis["Decile"] + 1  # 1-indexed

        fig = px.bar(blh_analysis, x="Decile", y="PM2.5",
                     text="PM2.5", height=380,
                     color="PM2.5",
                     color_continuous_scale="RdYlGn_r")
        fig.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
        )
        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(
            title="BLH decile (1 = shallowest 10%, 10 = deepest 10%)",
            gridcolor="rgba(255,255,255,0.08)",
        )
        fig.update_yaxes(title="Mean PM2.5 (µg/m³)",
                         range=[0, blh_analysis["PM2.5"].max() * 1.2],
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        shallow = blh_analysis.iloc[0]["PM2.5"]
        deep = blh_analysis.iloc[-1]["PM2.5"]
        ratio = shallow / deep

        st.markdown(f"""
<div class="phys-note">
<b>PM2.5 nearly doubles as the boundary layer collapses.</b> In the shallowest
10% of cases, mean PM2.5 is <b>{shallow:.2f} µg/m³</b>. In the deepest 10%,
it drops to <b>{deep:.2f} µg/m³</b> — a {ratio:.1f}× gap.<br><br>
The relationship is <b>monotonic</b> — every decile is lower than the one before.
This is the clearest single weather finding in the project. Shallow mixing layers
trap pollution near the surface; deep mixing layers disperse it.
</div>
""", unsafe_allow_html=True)

    # ---- Section 3: Regional BLH profiles ----
    with st.expander("Regional boundary layer profiles", expanded=False):
        regional_blh = (df_w.dropna(subset=["blh_mean"])
                        .groupby("region")["blh_mean"]
                        .mean().round(1).sort_values().reset_index())
        regional_blh.columns = ["Region", "BLH"]

        fig = px.bar(regional_blh, x="BLH", y="Region", orientation="h",
                     text="BLH", height=380,
                     color="Region", color_discrete_map=region_colors)
        fig.update_traces(
            texttemplate="%{text:.0f}",
            textposition="outside",
            cliponaxis=False,
        )
        fig.update_layout(
            showlegend=False,
            margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(title="Mean boundary layer height (m)",
                         range=[0, regional_blh["BLH"].max() * 1.15],
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="phys-note">
<b>Western Europe</b> has the highest boundary layer height — flat, maritime
terrain disperses pollution easily. <b>Southern Europe and the Western Balkans</b>
sit at the bottom — mountain topography traps pollution near the surface.<br><br>
The Western Balkans' 483 m combines with its coal-dependent heating to produce
Europe's worst air quality. Two factors compound: high emissions <i>and</i> low mixing.
</div>
""", unsafe_allow_html=True)

    # ---- Section 4: Weather–PM2.5 correlations ----
    with st.expander("Weather correlations with PM2.5", expanded=False):
        weather_vars = ["temp_mean", "blh_mean", "precip_sum", "wind_mean", "pressure_mean"]
        rows = []
        for col in weather_vars:
            sub = df_w[["pm25", col]].dropna()
            rho, p = stats.spearmanr(sub["pm25"], sub[col])
            rows.append({
                "Variable": col.replace("_mean", "").replace("_sum", ""),
                "Spearman ρ": round(rho, 3),
                "p-value": f"{p:.1e}",
            })

        corr_df = pd.DataFrame(rows).sort_values("Spearman ρ")

        fig = px.bar(corr_df, x="Spearman ρ", y="Variable", orientation="h",
                     text="Spearman ρ", height=320,
                     color="Spearman ρ",
                     color_continuous_scale="RdBu",
                     range_color=[-0.4, 0.4])
        fig.update_traces(
            texttemplate="%{text:.3f}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
        )
        fig.add_vline(x=0, line_color="rgba(255,255,255,0.3)", line_width=1)
        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(title="Spearman ρ (negative = higher value → lower PM2.5)",
                         range=[-0.45, 0.15],
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="phys-note">
<b>Temperature</b> (−0.32) is the strongest weather signal — cold days drive both
heating demand and shallower mixing layers. <b>BLH</b> (−0.30) is close behind.
<b>Precipitation</b> removes particles (−0.22). <b>Wind</b> is weak (−0.07) — the
ERA5 grid average smooths out local turbulence. <b>Pressure</b> is essentially flat (+0.02).<br><br>
All correlations are statistically significant (n = 82,754), but with a sample
this large even tiny effects reach significance. The <b>magnitude</b> of ρ is the
reliable guide.
</div>
""", unsafe_allow_html=True)

    # ---- Section 5: The complete causal chain ----
    with st.expander("The Western Balkans — the complete causal chain", expanded=False):
        st.markdown("""
<div class="causal-chain">
<b>1. Cold winter</b> → high heating demand<br>
&nbsp;&nbsp;&nbsp;&nbsp;↓<br>
<b>2. Coal combustion</b> emits SO₂ and fine PM2.5<br>
&nbsp;&nbsp;&nbsp;&nbsp;↓<br>
<b>3. Shallow boundary layer</b> (483 m avg) traps pollution near the surface<br>
&nbsp;&nbsp;&nbsp;&nbsp;↓<br>
<b>4. Mountain topography</b> further reduces atmospheric mixing<br>
&nbsp;&nbsp;&nbsp;&nbsp;↓<br>
<b>Result: Europe's worst air quality.</b> January PM2.5 reaches 52 µg/m³ in Bosnia — over 10× the WHO guideline.<br><br>
This chain explains why the Western Balkans is not just "another polluted region."
Three independent factors align in the same direction — high emissions, low mixing,
and cold-season heating peaks. Each one alone would be manageable. Together they compound.
</div>
""", unsafe_allow_html=True)

def tab_model(df_full):
    import pandas as pd
    import plotly.graph_objects as go

    st.markdown("""
<style>
    .tab-header {
        margin: 0 0 24px 0;
    }
    .tab-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .model-note {
        font-size: 0.88rem;
        color: #c0c0c0;
        line-height: 1.7;
        margin-top: 14px;
    }
    .model-note b { color: #ffffff; }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>The Model</h1>
    <p class="subtitle">Performance, drivers, ablation, and the seven experiments behind the final design.</p>
</div>
""", unsafe_allow_html=True)

    # ---- Section 1: Model comparison ----
    with st.expander("Model comparison", expanded=True):
        model_df = pd.DataFrame([
            {"Model": "Linear Regression (log)", "R²": 0.531, "RMSE": 4.692, "MAE": 2.824},
            {"Model": "Random Forest",           "R²": 0.644, "RMSE": 4.090, "MAE": 2.581},
            {"Model": "XGBoost (default)",       "R²": 0.694, "RMSE": 3.790, "MAE": 2.397},
            {"Model": "XGBoost (tuned)",         "R²": 0.710, "RMSE": 3.691, "MAE": 2.331},
        ])

        col1, col2 = st.columns([1, 1])

        with col1:
            fig = px.bar(model_df, x="Model", y="R²", text="R²",
                         height=340,
                         color="R²",
                         color_continuous_scale=["#9467bd", "#1f77b4", "#17becf", "#2ca02c"])
            fig.update_traces(
                texttemplate="%{text:.3f}",
                textposition="outside",
                cliponaxis=False,
                marker_line_width=0,
            )
            fig.update_layout(
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=0, r=20, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#ffffff"},
            )
            fig.update_xaxes(title="", tickangle=-25,
                             gridcolor="rgba(255,255,255,0.08)")
            fig.update_yaxes(title="Test R²", range=[0, 0.85],
                             gridcolor="rgba(255,255,255,0.08)")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("##### Metrics")
            st.dataframe(
                model_df.style.format({"R²": "{:.3f}", "RMSE": "{:.3f}", "MAE": "{:.3f}"}),
                use_container_width=True, hide_index=True,
            )

        st.markdown("""
<div class="model-note">
<b>Temporal train/test split:</b> train 2015–2021, test 2022–2023 — model
evaluated on years it never saw. <b>XGBoost (tuned)</b> wins on every metric.
The Random Forest shows severe overfitting (train R² 0.977 vs test 0.644).
</div>
""", unsafe_allow_html=True)

    # ---- Section 2: R² progression ----
    with st.expander("R² progression across the project", expanded=False):
        progression = pd.DataFrame([
            {"Config": "2 regions, no weather",                    "R²": 0.210},
            {"Config": "2 regions, with weather",                  "R²": 0.481},
            {"Config": "5 regions (8 countries), with weather",    "R²": 0.596},
            {"Config": "5 regions, with weather + BLH",            "R²": 0.632},
            {"Config": "7 regions (12 countries), with weather + BLH", "R²": 0.628},
            {"Config": "7 regions (14 countries), with weather + BLH", "R²": 0.645},
            {"Config": "8 regions (22 countries), with weather + BLH", "R²": 0.710},
        ])

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=progression["Config"],
            y=progression["R²"],
            mode="lines+markers+text",
            line=dict(color="#17becf", width=3),
            marker=dict(size=12, color="#17becf"),
            text=[f"{v:.3f}" for v in progression["R²"]],
            textposition="top center",
            textfont=dict(color="#ffffff", size=11),
            hovertemplate="%{x}<br>R² = %{y:.3f}<extra></extra>",
        ))
        fig.update_layout(
            height=420,
            margin=dict(l=0, r=20, t=30, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(title="", tickangle=-25,
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="Test R²", range=[0, 0.85],
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="model-note">
Three contributors drove the jump from 0.21 to 0.71:<br>
&nbsp;&nbsp;• <b>ERA5 weather features:</b> +0.27 R²<br>
&nbsp;&nbsp;• <b>Boundary layer height:</b> +0.04 R²<br>
&nbsp;&nbsp;• <b>Extended country coverage:</b> +0.08 R² (cumulative — the largest single jump came from adding the Western Balkans)<br><br>
The 8-region expansion gave the model the extreme high-pollution regime it
needed to learn. R² jumped from 0.645 to 0.710.
</div>
""", unsafe_allow_html=True)

    # ---- Section 3: Feature importance ----
    with st.expander("Feature importance (top 10)", expanded=False):
        imp = pd.DataFrame([
            {"Feature": "region_Nordics",         "Importance": 0.148},
            {"Feature": "region_Western Balkans", "Importance": 0.123},
            {"Feature": "region_Iberia",          "Importance": 0.106},
            {"Feature": "longitude",              "Importance": 0.058},
            {"Feature": "region_Eastern Europe",  "Importance": 0.057},
            {"Feature": "blh_mean",               "Importance": 0.048},
            {"Feature": "temp_mean",              "Importance": 0.043},
            {"Feature": "region_Southern Europe", "Importance": 0.041},
            {"Feature": "latitude",               "Importance": 0.039},
            {"Feature": "region_Southeastern Europe", "Importance": 0.039},
        ]).sort_values("Importance")

        fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                     text="Importance", height=420,
                     color="Importance",
                     color_continuous_scale="Viridis")
        fig.update_traces(
            texttemplate="%{text:.3f}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
        )
        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(title="Feature importance",
                         range=[0, 0.18],
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="model-note">
<b>Regional anchors dominate.</b> Nordics, Western Balkans, and Iberia together
account for ~38% of importance. <b>Longitude</b> at 0.058 shows the model has
also learned the continuous east–west gradient. <b>Boundary layer height</b> enters
the top 6 — the physics is in the model.
</div>
""", unsafe_allow_html=True)

    # ---- Section 4: SHAP summary ----
    with st.expander("SHAP analysis — what the model actually learned", expanded=False):
        shap_data = pd.DataFrame([
            {"Feature": "longitude",     "SHAP": 2.27},
            {"Feature": "year",          "SHAP": 1.46},
            {"Feature": "blh_mean",      "SHAP": 1.33},
            {"Feature": "latitude",      "SHAP": 1.05},
            {"Feature": "temp_mean",     "SHAP": 0.91},
            {"Feature": "month_cos",     "SHAP": 0.68},
            {"Feature": "pressure_mean", "SHAP": 0.67},
            {"Feature": "month_sin",     "SHAP": 0.61},
            {"Feature": "dewpoint_mean", "SHAP": 0.61},
            {"Feature": "precip_sum",    "SHAP": 0.53},
        ]).sort_values("SHAP")

        fig = px.bar(shap_data, x="SHAP", y="Feature", orientation="h",
                     text="SHAP", height=380,
                     color="SHAP",
                     color_continuous_scale="Plasma")
        fig.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
        )
        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(title="Mean |SHAP| (standardized units)",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="model-note">
<b>Geography dominates as a continuous gradient</b>, not as discrete region
labels. <b>Longitude</b> is the top signal, <b>latitude</b> fourth.
<b>BLH</b> enters at #3 — three independent analyses (gain-based, per-region,
SHAP) all agree that boundary layer height matters.
</div>
""", unsafe_allow_html=True)

    # ---- Section 5: Region ablation ----
    with st.expander("Region ablation — is the model predictive?", expanded=False):
        ablation = pd.DataFrame([
            {"Variant": "Production\n(14 features, region included)", "R²": 0.7098, "color": "#17becf"},
            {"Variant": "No region\n(13 features, coords kept)",       "R²": 0.7072, "color": "#17becf"},
            {"Variant": "No region, no coords\n(11 features)",         "R²": 0.3848, "color": "#d62728"},
        ])

        fig = px.bar(ablation, x="Variant", y="R²", text="R²",
                     height=380,
                     color="Variant",
                     color_discrete_map={
                         "Production\n(14 features, region included)": "#17becf",
                         "No region\n(13 features, coords kept)":      "#17becf",
                         "No region, no coords\n(11 features)":        "#d62728",
                     })
        fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
        )
        fig.update_layout(
            showlegend=False,
            margin=dict(l=0, r=20, t=40, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        fig.update_xaxes(title="", gridcolor="rgba(255,255,255,0.05)")
        fig.update_yaxes(title="Test R²", range=[0, 0.85],
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="model-note">
<b>The reviewer concern:</b> "the model uses region as a feature — doesn't that
make it descriptive, not predictive?"<br><br>
<b>Result:</b> Removing region while keeping coordinates changes R² by
<b>0.003 — noise</b>. Removing coordinates as well collapses it by <b>0.325</b>.<br><br>
The model learns <b>continuous geographic structure</b>, not regional averages.
Region and coordinates are interchangeable — both encode the same underlying
information. It is genuinely predictive for a known location.
</div>
""", unsafe_allow_html=True)

    # ---- Section 6: Seasonal R² breakdown ----
    with st.expander("Seasonal performance breakdown", expanded=False):
        seasonal_df = pd.DataFrame([
            {"Season": "Winter (Dec–Feb)", "R²": 0.726, "RMSE": 4.98, "Bias":  0.47, "n": 282},
            {"Season": "Spring (Mar–May)", "R²": 0.662, "RMSE": 3.55, "Bias": -0.22, "n": 89},
            {"Season": "Summer (Jun–Aug)", "R²": 0.500, "RMSE": 2.23, "Bias":  0.44, "n": 0},
            {"Season": "Autumn (Sep–Nov)", "R²": 0.629, "RMSE": 3.45, "Bias":  1.18, "n": 67},
        ])

        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(seasonal_df, x="Season", y="R²", text="R²",
                         height=340,
                         color="R²",
                         color_continuous_scale=["#d62728", "#ffc107", "#2ca02c"])
            fig.update_traces(
                texttemplate="%{text:.3f}",
                textposition="outside",
                cliponaxis=False,
                marker_line_width=0,
            )
            fig.update_layout(
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=0, r=20, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#ffffff"},
            )
            fig.update_xaxes(title="", gridcolor="rgba(255,255,255,0.08)")
            fig.update_yaxes(title="R²", range=[0, 0.85],
                             gridcolor="rgba(255,255,255,0.08)")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(seasonal_df, x="Season", y="RMSE", text="RMSE",
                         height=340,
                         color="RMSE",
                         color_continuous_scale=["#2ca02c", "#ffc107", "#d62728"])
            fig.update_traces(
                texttemplate="%{text:.2f}",
                textposition="outside",
                cliponaxis=False,
                marker_line_width=0,
            )
            fig.update_layout(
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=0, r=20, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#ffffff"},
            )
            fig.update_xaxes(title="", gridcolor="rgba(255,255,255,0.08)")
            fig.update_yaxes(title="RMSE (µg/m³)", range=[0, 6],
                             gridcolor="rgba(255,255,255,0.08)")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="model-note">
<b>Summer has the LOWEST R² but the LOWEST RMSE.</b> R² is low because summer
variance is low — not because the model is bad. The model is accurate everywhere;
R² is only meaningful where pollution varies.<br><br>
<b>Extreme-value bias concentrates in the cold months:</b> winter bias −5.62,
spring −6.87. January and March dominate — cold snaps interacting with heating
season, the seasonal structure that monthly features can't fully capture.
</div>
""", unsafe_allow_html=True)

    # ---- Section 7: Experiment journey ----
    with st.expander("The seven experiments", expanded=False):
        experiments = pd.DataFrame([
            {"#": 1, "Experiment": "Boundary layer height (BLH)",       "Verdict": "✅ Adopted",         "Result": "R² 0.596 → 0.632"},
            {"#": 2, "Experiment": "Extended country coverage",          "Verdict": "✅ Adopted",         "Result": "R² → 0.710, extreme bias halved"},
            {"#": 3, "Experiment": "Per-region models",                  "Verdict": "⚠️ Insight only",   "Result": "Weighted R² 0.618 (worse than global)"},
            {"#": 4, "Experiment": "SHAP analysis",                      "Verdict": "⚠️ Insight only",   "Result": "Confirmed physics (longitude, year, BLH)"},
            {"#": 5, "Experiment": "Region ablation",                    "Verdict": "✅ Diagnostic",     "Result": "ΔR² = 0.003 — model is predictive"},
            {"#": 6, "Experiment": "Extreme-value remedies",             "Verdict": "❌ Not adopted",     "Result": "Quantile + log-target both failed"},
            {"#": 7, "Experiment": "Hourly features",                    "Verdict": "❌ Rejected",        "Result": "Leakage in same-month variant"},
        ])

        st.dataframe(
            experiments[["#", "Experiment", "Verdict", "Result"]],
            use_container_width=True, hide_index=True,
        )

        st.markdown("""
<div class="model-note">
<b>Two adopted</b> (BLH, extended countries), <b>two rejected</b> (extreme-value
remedies, hourly features), <b>three diagnostics/insights</b> (per-region, SHAP,
ablation).<br><br>
The rejected experiments matter as much as the adopted ones — they document
what <i>doesn't</i> work and why. Experiment 7 is a good example: same-month
hourly features gave R² = 0.924, which was <b>leakage</b>, not success. The
lagged version was honest but made extremes worse.
</div>
""", unsafe_allow_html=True)

def tab_methods(df_full):
    import pandas as pd
    import numpy as np
    from scipy import stats
    import plotly.graph_objects as go

    st.markdown("""
<style>
    .tab-header {
        margin: 0 0 24px 0;
    }
    .tab-header .accent {
        width: 60px;
        height: 4px;
        border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 10px 0;
        line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem;
        color: #c0c0c0;
        margin: 0;
        font-weight: 400;
    }
    .method-note {
        font-size: 0.88rem;
        color: #c0c0c0;
        line-height: 1.7;
        margin-top: 14px;
    }
    .method-note b { color: #ffffff; }
    .code-line {
        font-family: 'SF Mono', 'Consolas', monospace;
        font-size: 0.82rem;
        color: #17becf;
        background: rgba(255, 255, 255, 0.04);
        padding: 2px 6px;
        border-radius: 3px;
    }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>Methods</h1>
    <p class="subtitle">The statistical foundations — distribution, correlations, composition, and the SQL evidence.</p>
</div>
""", unsafe_allow_html=True)

    # ---- Section 1: Univariate distribution ----
    with st.expander("Distribution of PM2.5", expanded=True):
        pm = df_full["pm25"].dropna()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean", f"{pm.mean():.2f} µg/m³")
        col2.metric("Median", f"{pm.median():.2f} µg/m³")
        col3.metric("Std Dev", f"{pm.std():.2f}")
        col4.metric("Skewness", f"{pm.skew():.2f}")

        # Histogram (clipped for visibility)
        clipped = pm.clip(upper=50)
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=clipped, nbinsx=60,
            marker=dict(color="#17becf", line=dict(color="rgba(0,0,0,0.3)", width=0.5)),
            name="PM2.5",
        ))
        fig.add_vline(x=pm.mean(), line_dash="dash", line_color="#ffc107",
                      annotation_text=f"Mean {pm.mean():.2f}",
                      annotation_position="top right",
                      annotation_font_color="#ffc107", annotation_font_size=11)
        fig.add_vline(x=pm.median(), line_dash="dash", line_color="#ff7f0e",
                      annotation_text=f"Median {pm.median():.2f}",
                      annotation_position="top left",
                      annotation_font_color="#ff7f0e", annotation_font_size=11)
        fig.update_layout(
            height=380,
            margin=dict(l=0, r=20, t=40, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            showlegend=False,
        )
        fig.update_xaxes(title="PM2.5 (µg/m³) — clipped at 50 for visibility",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="Frequency",
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        # Shapiro-Wilk on a sample
        sample = pm.sample(min(5000, len(pm)), random_state=42)
        w_stat, p_val = stats.shapiro(sample)

        st.markdown(f"""
<div class="method-note">
<b>Distribution:</b> extremely right-skewed (skewness = {pm.skew():.2f},
kurtosis = {pm.kurtosis():.2f}). Mean exceeds median — the signature of a
long right tail.<br>
<b>Range:</b> {pm.min():.2f} to {pm.max():.2f} µg/m³. The max is roughly
{pm.max()/pm.median():.0f}× the median.<br>
<b>Shapiro-Wilk</b> (n = {len(sample):,}): W = {w_stat:.4f}, p = {p_val:.1e}.
PM2.5 is <b>not normally distributed</b> — this is why we use non-parametric
tests throughout (<span class="code-line">Kruskal-Wallis</span>,
<span class="code-line">Spearman</span>).<br><br>
<b>Decision:</b> we deliberately did <i>not</i> log-transform the target. The
skew comes from real pollution episodes (Bosnian winter coal events reaching
150+ µg/m³) — not from a measurement artifact. Log-transforming would compress
the extremes that are the most policy-relevant part of the signal.
</div>
""", unsafe_allow_html=True)

    # ---- Section 2: Spearman correlation matrix ----
    with st.expander("Spearman correlation matrix", expanded=False):
        numeric_cols = ["pm25", "pm10", "no2", "o3", "year", "month", "latitude", "longitude"]
        available = [c for c in numeric_cols if c in df_full.columns]

        if len(available) < 2:
            st.info("Not enough numeric columns available in df_full.")
        else:
            corr_df = df_full[available].dropna()
            spearman_corr = corr_df.corr(method="spearman")

            fig = px.imshow(spearman_corr, text_auto=".2f",
                            color_continuous_scale="RdBu_r",
                            color_continuous_midpoint=0.0,
                            zmin=-1, zmax=1,
                            aspect="auto", height=520)
            fig.update_layout(
                margin=dict(l=0, r=20, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#ffffff"},
            )
            st.plotly_chart(fig, use_container_width=True)

            # Correlations with PM2.5
            if "pm25" in available and "pm10" in available:
                st.markdown("##### Correlations with PM2.5")
                rows = []
                for col in available:
                    if col == "pm25":
                        continue
                    sub = df_full[["pm25", col]].dropna()
                    rho, p = stats.spearmanr(sub["pm25"], sub[col])
                    rows.append({
                        "Variable": col,
                        "Spearman ρ": round(rho, 3),
                        "p-value": f"{p:.1e}",
                    })
                corr_table = pd.DataFrame(rows).sort_values("Spearman ρ", ascending=False)
                st.dataframe(corr_table, use_container_width=True, hide_index=True)

        st.markdown("""
<div class="method-note">
<b>PM10 (ρ = 0.81)</b> is the strongest correlate — same source. <b>NO₂ (0.57)</b>
shows the traffic signal. <b>Longitude (0.38)</b> beats <b>latitude (0.04)</b> —
the pollution gradient runs east–west, not north–south.<br><br>
<b>All correlations are statistically significant</b> (n = 82,754), but with a
sample this large, even negligible effects reach p &lt; 0.001. Latitude reaches
p = 7×10⁻¹⁸ despite ρ = 0.04. <b>The magnitude of ρ is the reliable guide.</b><br><br>
<b>Modeling decision:</b> PM10, NO₂, and O₃ are excluded from ML features —
they're co-measured pollutants at the same stations. Including them would leak
the target.
</div>
""", unsafe_allow_html=True)

    # ---- Section 3: Station-type composition ----
    with st.expander("Station-type composition (chi-square test)", expanded=False):
        contingency = pd.crosstab(df_full["region"], df_full["station_type"])
        chi2, p, dof, expected = stats.chi2_contingency(contingency)
        n = contingency.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1)))

        # Percentage table
        pct = (contingency.div(contingency.sum(axis=1), axis=0) * 100).round(1)

        st.markdown("##### Composition per region (%)")
        st.dataframe(pct, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Chi-square", f"{chi2:,.0f}")
        col2.metric("Degrees of freedom", dof)
        col3.metric("Cramér's V", f"{cramers_v:.3f}")

        # Stacked bar
        pct_long = pct.reset_index().melt(
            id_vars="region", var_name="Station Type", value_name="Percent"
        )
        fig = px.bar(pct_long, x="Percent", y="region", color="Station Type",
                     orientation="h", height=400,
                     color_discrete_map={
                         "background": "#888888",
                         "industrial": "#ff7f0e",
                         "traffic":    "#17becf",
                     })
        fig.update_layout(
            barmode="stack",
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        )
        fig.update_xaxes(title="Percent of stations",
                         range=[0, 100],
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
<div class="method-note">
<b>Chi-square = {chi2:,.0f}, p &lt; 0.001, Cramér's V = {cramers_v:.3f}</b>
(small-medium effect). The regions have meaningfully different station-type
compositions.<br><br>
<b>Eastern Europe</b> is 86% background, only 2% industrial. <b>Nordics</b> is
66% traffic-dominated. <b>Iberia</b> has the most industrial stations (27%).<br><br>
<b>Why this matters:</b> regional averages are partly shaped by which stations
exist there. This is documented as a data limitation — not corrected for, but
disclosed.
</div>
""", unsafe_allow_html=True)

        # ---- Section 4: SQL window-function findings ----
    with st.expander("SQL window-function findings", expanded=False):
        st.markdown("""
Four window-function queries (`sql/11_window_functions.sql`) run directly against
MySQL. The visuals below reproduce the three key findings — year-over-year
improvement, rolling 3-month averages, and station ranking within region.
""")

        # ---- Chart 1: Year-over-year trend per region ----
        st.markdown("##### Year-over-year improvement (per region)")
        yearly = (df_full.groupby(["region", "year"])["pm25"]
                  .mean().round(2).reset_index())
        yearly.columns = ["Region", "Year", "PM2.5"]

        fig = px.line(yearly, x="Year", y="PM2.5", color="Region",
                      markers=True, color_discrete_map=region_colors,
                      height=400)
        fig.update_layout(
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )
        fig.update_xaxes(dtick=1, title="Year",
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="Mean PM2.5 (µg/m³)",
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="method-note">
<b>Ranked by total decline 2015 → 2023:</b> the steepest reductions are in
the Western Balkans and Eastern Europe — the highest-emitting regions. The
Nordics started clean and stayed clean. Continental trend is downward across
all eight regions.
</div>
""", unsafe_allow_html=True)

        # ---- Chart 2: Rolling 3-month average ----
        st.markdown("##### Rolling 3-month average (3 key regions)")
        # Smooth monthly series per region
        monthly = (df_full.groupby(["region", "year", "month"])["pm25"]
                   .mean().reset_index())
        monthly["date_idx"] = monthly["year"] * 12 + monthly["month"]
        monthly = monthly.sort_values(["region", "date_idx"])

        # Rolling mean of 3, per region
        monthly["rolling3"] = (monthly.groupby("region")["pm25"]
                               .transform(lambda s: s.rolling(3, min_periods=1).mean()))

        focus_regions = ["Western Balkans", "Central Europe", "Nordics"]
        monthly_focus = monthly[monthly["region"].isin(focus_regions)].copy()

        fig = px.line(monthly_focus, x="date_idx", y="rolling3",
                      color="region", color_discrete_map=region_colors,
                      height=400)
        fig.update_layout(
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        )
        fig.update_xaxes(title="Year",
                         tickmode="array",
                         tickvals=[2015*12+1, 2016*12+1, 2017*12+1, 2018*12+1,
                                   2019*12+1, 2020*12+1, 2021*12+1, 2022*12+1,
                                   2023*12+1],
                         ticktext=["2015","2016","2017","2018","2019","2020",
                                   "2021","2022","2023"],
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="Rolling 3-month mean PM2.5 (µg/m³)",
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="method-note">
The rolling average smooths month-to-month noise and reveals the
<b>trend + seasonal structure</b> in the same curve. The Western Balkans'
large swings reflect winter coal-heating peaks; Central Europe shows a
steady downward drift; the Nordics are almost flat.
</div>
""", unsafe_allow_html=True)

        # ---- Chart 3: Top stations per region ----
        st.markdown("##### Highest-polluting stations within each region")
        station_means = (df_full.groupby(["region", "station_id"])["pm25"]
                         .mean().round(1).reset_index())
        station_means.columns = ["Region", "Station", "PM2.5"]

        top_per_region = (station_means.sort_values("PM2.5", ascending=False)
                          .groupby("Region").head(3).reset_index(drop=True))

        fig = px.bar(
            top_per_region.sort_values("PM2.5", ascending=True),
            x="PM2.5", y="Station", orientation="h",
            color="Region", color_discrete_map=region_colors,
            height=620, text="PM2.5",
        )
        fig.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
        )
        fig.update_layout(
            margin=dict(l=0, r=60, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            showlegend=False,
        )
        fig.update_xaxes(title="Mean PM2.5 (µg/m³)",
                         range=[0, top_per_region["PM2.5"].max() * 1.18],
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)",
                         tickfont=dict(size=10))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="method-note">
The window function <span class="code-line">RANK() OVER (PARTITION BY region
ORDER BY avg_pm25 DESC)</span> surfaces the worst stations in each region.
The Western Balkans' top stations sit above 60 µg/m³ — <b>12× the WHO guideline</b>.
Not one region's worst station is below the threshold.
</div>
""", unsafe_allow_html=True)

    # ---- Section 5: Data quality and filtering ----
    with st.expander("Data quality and filtering", expanded=False):
        st.markdown("""
<div class="method-note">
<b>Source:</b> EEA Air Quality (Zenodo, v3) + ERA5 reanalysis (Copernicus CDS).<br>
<b>Coverage filter:</b> stations required ≥ 75% monthly data coverage for PM2.5
— standard for a valid annual mean.<br>
<b>Geographic filter:</b> mainland Europe, latitude 35–72°N, longitude −10 to 46°E.<br>
<b>Countries:</b> 22 focus countries — the analysis excludes eastern Europe
beyond Poland and Romania, and Africa/Middle East stations in the EEA dataset.<br><br>
<b>Known gaps:</b><br>
&nbsp;&nbsp;• Turkey: no 2023 data (not yet published to EEA).<br>
&nbsp;&nbsp;• UK: 2020–2021 missing (post-Brexit EEA reporting gap).
Belgium and the Netherlands fill the Western Europe trend line.<br>
&nbsp;&nbsp;• Small regions: Western Balkans has 52 stations total.
Bosnia specifically has 16 — noisier regional averages.<br><br>
<b>Not imputed:</b> gaps are documented, not filled. This is intentional —
imputing would hide uncertainty the audience should see.
</div>
""", unsafe_allow_html=True)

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

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "PREDICTION", "WHERE", "WHEN", "CHEMISTRY", "PHYSICS", "MODEL", "METHODS"
    ])

    with tab1:
        tab_prediction()

    with tab2:
        tab_where(df, df_full)

    with tab3:
        tab_when(df, df_full)

    with tab4:
        tab_chemistry(df_full)

    with tab5:
        tab_physics(df_full)

    with tab6:
        tab_model(df_full)

    with tab7:
        tab_methods(df_full)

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
            padding-left: 60px !important;
            padding-right: 60px !important;
            max-width: 100% !important;
        }
        /* Fixed-position presentation nav on the right side */
        .st-key-pres_nav {
            position: fixed !important;
            right: 20px !important;
            bottom: 20px !important;
            width: 100px !important;
            padding: 12px 10px !important;
            background: rgba(18, 22, 30, 0.9) !important;
            border: 1px solid rgba(255, 255, 255, 0.10) !important;
            border-radius: 10px !important;
            z-index: 99999 !important;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
        }
        .st-key-pres_nav [data-testid="stHorizontalBlock"] {
            gap: 6px !important;
        }
        .st-key-pres_nav button {
            padding: 8px 0 !important;
            font-size: 1.1rem !important;
            min-height: 42px !important;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("---")

    slide_fns = {
        1: slide_01_title,
        2: slide_02_brief,
        3: slide_03_regions,
        4: slide_04_glossary,
        5: slide_05_data,
        6: slide_06_where,
        7: slide_07_when,
        8: slide_08_fingerprints,
        9: slide_09_cities,
        10: slide_10_model,
        11: slide_11_limits,
        12: slide_12_recommendations,
    }
    slide_fns[st.session_state.slide]()
else:
    explorer_mode()

# Footer
st.markdown("---")
st.caption("Built with Streamlit · Data: EEA + ERA5 · Model: XGBoost (R² = 0.710)")