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
<b>Extreme winter peaks:</b> Western Balkans (Jan 52), Turkey (Nov 31), Poland (Jan 31) — coal-driven, health-critical<br>
<b>Moderate winter:</b> Central and Southern Europe — heating + traffic<br>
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
        ("Western Balkans",      "#e377c2", "Coal phase-out for residential heating and power",           "SO₂ = 3.5× EU average"),
        ("Southeastern Europe",  "#8c564b", "Coal transition + traffic controls, dust-aware monitoring",   "PM10/PM2.5 spike · NO₂ elevated"),
        ("Eastern Europe",       "#d62728", "Residential heating and coal — winter episodes",              "Temperature dominates"),
        ("Southern Europe",      "#17becf", "Traffic + heating standards — winter peaks",                  "Winter PM2.5 spikes"),
        ("Central Europe",       "#1f77b4", "Traffic + heating standards — moderate winter profile",       "Winter peaks from heating"),
        ("Western Europe",       "#9467bd", "Traffic electrification — monitor the spring peak",           "NO₂ elevated · spring plateau"),
        ("Iberia",               "#ff7f0e", "Local-source controls + Saharan dust preparation",            "PM10/PM2.5 > 2.0 · O₃ elevated"),
        ("Nordics",              "#2ca02c", "Preserve the low baseline — address road-dust episodes",      "Already cleanest"),
    ]

    rows_html = ""
    for region, color, action, evidence in recs:
        rows_html += (
            f'<tr>'
            f'<td class="region" style="color:{color};">{region}</td>'
            f'<td>{action}</td>'
            f'<td class="evidence">{evidence}</td>'
            f'</tr>'
        )

    st.markdown(
        f'<table class="rec-table">'
        f'<thead><tr>'
        f'<th>Region</th><th>Priority intervention</th><th>Evidence</th>'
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
    col1, col2, col3 = st.columns([1, 4, 1])
    with col1:
        if st.button("← Back", disabled=st.session_state.slide == 1, width="stretch"):
            st.session_state.slide -= 1
            st.rerun()
    with col2:
        st.markdown(
            f"<div style='text-align:center;color:#666;padding-top:8px'>"
            f"Slide {st.session_state.slide} of 12</div>",
            unsafe_allow_html=True,
        )
    with col3:
        if st.button("Next →", disabled=st.session_state.slide == 12, width="stretch"):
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