# app.py
# Purpose: Air Quality Across Europe — interactive dashboard.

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
from sqlalchemy.exc import OperationalError, InterfaceError

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Air Quality Across Europe",
    page_icon="🌍",
    layout="wide",
)

# ---------- Sidebar: narrow width, tighter spacing ----------
st.markdown("""
<style>
    /* Narrower sidebar */
    [data-testid="stSidebar"] {
        width: 200px !important;
        min-width: 200px !important;
        max-width: 200px !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        width: 200px !important;
    }

    /* Compact header */
    [data-testid="stSidebar"] h3 {
        font-size: 1rem !important;
        margin-bottom: 0.5rem !important;
    }

    /* Tighter radio spacing */
    [data-testid="stSidebar"] .stRadio > div {
        gap: 0.1rem !important;
    }
    [data-testid="stSidebar"] .stRadio label {
        padding-top: 2px !important;
        padding-bottom: 2px !important;
        font-size: 0.9rem !important;
    }
    [data-testid="stSidebar"] .stRadio p {
        font-size: 0.9rem !important;
        margin-bottom: 0 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Data + model loading (cached once)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    try:
        engine = get_engine()
        with engine.connect() as conn:
            monthly = pd.read_sql("SELECT * FROM pm25_monthly_ext", conn)
            combined = pd.read_sql("SELECT * FROM pm25_with_weather_ext", conn)
        return monthly, combined, "MySQL"
    except (OperationalError, InterfaceError, KeyError):
        monthly = pd.read_csv("app_data/pm25_monthly_ext.csv")
        combined = pd.read_csv("app_data/pm25_with_weather_ext.csv")
        return monthly, combined, "CSV"

@st.cache_resource
def load_model():
    return joblib.load("models/xgb_pm25_with_weather.joblib")

with st.spinner("Loading data..."):
    df_monthly, df_full, data_source = load_data()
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
            "axis": {
                "range": [0, 1],
                "tickwidth": 0,
                "tickcolor": "rgba(0,0,0,0)",
                "tickfont": {"color": "rgba(0,0,0,0)", "size": 1},
                "tickvals": [0, 0.21, 0.5, 0.710, 1.0],
                "ticktext": ["", "", "", "", ""],
            },
            "bar": {"color": "#17becf", "thickness": 0.18},
            "bgcolor": "rgba(255,255,255,0.04)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 0.21],    "color": "rgba(214, 39, 40, 0.15)"},
                {"range": [0.21, 0.5],  "color": "rgba(255, 193, 7, 0.12)"},
                {"range": [0.5, 0.710], "color": "rgba(23, 190, 207, 0.18)"},
                {"range": [0.710, 1.0], "color": "rgba(255, 255, 255, 0.03)"},
            ],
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

# =========================================================
# Tab PREDICTION
# =========================================================

def tab_prediction():
    import pandas as pd
    from pathlib import Path

    st.markdown("""
<style>
    .pred-header { margin: 0 0 24px 0; }
    .pred-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .pred-header h1 {
        font-size: 2.2rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .pred-header .subtitle {
        font-size: 1rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
    .pred-note {
        font-size: 0.85rem; color: #c0c0c0; line-height: 1.6;
        padding: 14px 20px;
        background: rgba(255, 255, 255, 0.04);
        border-left: 3px solid #17becf; border-radius: 4px;
        margin-top: 20px;
    }
    .pred-note b { color: #ffffff; }
    .hist-table {
        width: 100%; border-collapse: collapse; margin-top: 22px;
    }
    .hist-table th {
        text-align: left; font-size: 0.78rem; font-weight: 600;
        letter-spacing: 0.08em; text-transform: uppercase;
        color: #c0c0c0; padding: 8px 14px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .hist-table td {
        padding: 14px; font-size: 0.92rem; color: #cfcfcf;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        vertical-align: middle;
    }
    .hist-table td.city { font-weight: 700; color: #ffffff; }
    .hist-table td.num {
        font-family: 'SF Mono', 'Consolas', monospace;
        font-weight: 600; color: #17becf;
    }
</style>
<div class="pred-header">
    <div class="accent"></div>
    <h1>Predict PM2.5 for a City</h1>
    <p class="subtitle">Pick a city and a month — see the model's estimate and how it compares to the historical average.</p>
</div>
""", unsafe_allow_html=True)

    # ---- Cities in the model prediction ----
    @st.cache_data
    def compute_best_cities(_df_full):
        csv_path = Path("app_data/test_predictions.csv")
        if not csv_path.exists():
            return None

        preds = pd.read_csv(csv_path)
        pred_col = next((c for c in ["prediction", "pm25_pred", "pred",
                                      "y_pred", "predicted"]
                         if c in preds.columns), None)
        actual_col = next((c for c in ["pm25", "actual", "y_true",
                                        "pm25_actual"]
                           if c in preds.columns), None)
        if pred_col is None or actual_col is None:
            return None

        station_map = get_station_city_map(_df_full)
        preds = preds.merge(station_map, on="station_id", how="left")
        preds = preds[preds["distance_km"] <= 50]

        rows = []
        for city, grp in preds.groupby("city"):
            if len(grp) < 100:
                continue
            actual = grp[actual_col].astype(float)
            pred = grp[pred_col].astype(float)
            rmse = float(np.sqrt(((actual - pred) ** 2).mean()))
            rows.append({"City": city, "RMSE": rmse})

        if not rows:
            return None
        return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

    df_acc = compute_best_cities(df_full)

    if df_acc is None:
        st.warning(
            "Could not compute city accuracy from `app_data/test_predictions.csv`. "
            "Falling back to all cities."
        )
        city_names = [
            "Sarajevo", "Skopje", "Krakow", "Istanbul",
            "Naples", "Athens", "Paris", "Berlin",
            "Madrid", "London", "Oslo", "Stockholm",
        ]
    else:
        city_names = df_acc.head(12)["City"].tolist()

    # ---- Region lookup per city ----
    station_region = (df_full.groupby("station_id")["region"]
                      .first().reset_index())
    station_map = get_station_city_map(df_full)
    city_region_df = (station_map
                      .merge(station_region, on="station_id", how="left")
                      .groupby("city")["region"]
                      .agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "Central Europe")
                      .reset_index())
    city_region_map = dict(zip(city_region_df["city"], city_region_df["region"]))

    # ---- Historical averages ----
    @st.cache_data
    def compute_city_history(_df):
        meta = _df[["station_id", "latitude", "longitude"]].drop_duplicates()
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(major_cities[["lat", "lon"]].values)
        dist, idx = nn.kneighbors(meta[["latitude", "longitude"]].values)
        meta["city"] = major_cities.iloc[idx.flatten()]["city"].values
        meta["distance_km"] = dist.flatten() * 111
        merged = _df.merge(meta[["station_id", "city", "distance_km"]],
                           on="station_id", how="left")
        merged = merged[merged["distance_km"] <= 50]
        return merged.groupby(["city", "month"])["pm25"].mean()

    city_history = compute_city_history(df_full)

    def month_to_temp(month):
        if month in (12, 1, 2):
            return "Cold"
        if month in (6, 7, 8):
            return "Warm"
        return "Typical"

    month_names = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]

    # ---- Single-city inputs ----
    col1, col2 = st.columns([1, 1])
    with col1:
        city = st.selectbox("City", city_names, index=0, key="pred_city")
    with col2:
        month = st.slider("Month", 1, 12, 1, key="pred_month", format="%d")
        st.markdown(
            f'<div style="font-size:0.85rem;color:#c0c0c0;margin-top:-6px;">'
            f'<b style="color:#fff;">{month_names[month-1]}</b></div>',
            unsafe_allow_html=True,
        )

    temp_level = month_to_temp(month)
    region = city_region_map.get(city, "Central Europe")

    prediction = predict_scenario(region, "background", month, temp_level)

    st.markdown("---")

    # ---- Prediction vs history ----
    try:
        hist = city_history.loc[(city, month)]
    except KeyError:
        hist = float("nan")

    col_pred, col_hist = st.columns(2)
    col_pred.metric(f"Model prediction · {city}", f"{prediction:.1f} µg/m³")
    col_hist.metric(f"Historical average · {month_names[month-1]}", f"{hist:.1f} µg/m³")

    st.markdown(f"""
<div class="pred-note">
    <b>What this does:</b> the model predicts monthly PM2.5 for a <i>background</i>
    monitoring station in {city}'s region, for {month_names[month-1]}. The
    historical average shows what the actual data recorded for {city} in that month
    across all years.<br><br>
</div>
""", unsafe_allow_html=True)

# =========================================================
# Tab WHERE
# =========================================================

def tab_where(df, df_full):
    import plotly.graph_objects as go 

    st.markdown("""
<style>
    .tab-header { margin: 0 0 24px 0; }
    .tab-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
    .station-explainer {
        font-size: 0.85rem;
        color: #c0c0c0;
        margin: 0 0 20px 0;
        line-height: 1.6;
    }
    .station-explainer b { color: #ffffff; }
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
<div class="tab-header">
    <div class="accent"></div>
    <h1>Where Is the Problem Worst?</h1>
    <p class="subtitle">Regional, country, city, and station-level views. All sections respect the sidebar filters.</p>
</div>
""", unsafe_allow_html=True)

    # =========================================================
    # 1: Regional comparison
    # =========================================================
    with st.expander("Regional comparison", expanded=True):
        region_means = df.groupby("region")["pm25"].mean().sort_values(ascending=False)
        
        bar_df = region_means.reset_index()
        bar_df.columns = ["Region", "PM2.5"]
        bar_df = bar_df.sort_values("PM2.5", ascending=True)

        # Base Figure (Starts at 0, NO TEXT)
        fig = go.Figure(
            data=[go.Bar(
                x=[0] * len(bar_df),
                y=bar_df["Region"],
                orientation="h",
                marker_color=[region_colors[r] for r in bar_df["Region"]],
                text=[""] * len(bar_df),
                textposition="none", 
            )]
        )

        # Animation Frames
        frames = []
        for step in range(1, 11):
            frame_data = bar_df.copy()
            frame_data["PM2.5"] = frame_data["PM2.5"] * (step / 10)
            frames.append(go.Frame(
                data=[go.Bar(
                    x=frame_data["PM2.5"],
                    y=frame_data["Region"],
                    orientation="h",
                    marker_color=[region_colors[r] for r in frame_data["Region"]],
                    text=[f"{v:.2f}" for v in frame_data["PM2.5"]],
                    textposition="outside",
                )]
            ))
        fig.frames = frames

        # Play Button and Layout
        fig.update_layout(
            updatemenus=[dict(
                type="buttons", showactive=False, x=0.05, y=-0.18, xanchor="left", yanchor="top",
                buttons=[dict(
                    label="▶",
                    method="animate",
                    args=[None, dict(frame=dict(duration=100, redraw=True), fromcurrent=True, transition=dict(duration=100))]
                )]
            )],
            margin=dict(l=0, r=80, t=40, b=80),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
        )
        
        fig.update_xaxes(title="Mean PM2.5 (µg/m³)", range=[0, 30], gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        
        # Add the WHO line
        fig.add_vline(x=5, line_dash="dash", line_color="#d62728", line_width=1.5)
        fig.add_annotation(x=5, xref="x", y=1.06, yref="paper", text="WHO · 5 µg/m³", showarrow=False, font=dict(color="#ff6b6b", size=11), xanchor="left")

        st.plotly_chart(fig, use_container_width=True)

        # --- THE REVEAL BUTTON ---
        st.markdown("<br>", unsafe_allow_html=True)
        
        st.markdown("""
        <style>
            .st-key-reveal_gap_btn button {
                background-color: transparent !important;
                color: #ffc107 !important;
                border: 1px solid rgba(255, 193, 7, 0.4) !important;
                padding: 4px 16px !important;
                font-size: 0.85rem !important;
                font-weight: 600 !important;
                margin: 0 auto !important;
                display: block !important;
                width: fit-content !important;
                border-radius: 20px !important;
                transition: all 0.2s ease !important;
            }
            .st-key-reveal_gap_btn button:hover {
                background-color: rgba(255, 193, 7, 0.1) !important;
                border-color: #ffc107 !important;
            }
        </style>
        """, unsafe_allow_html=True)

        if st.button("Show", key="reveal_gap_btn"):
            st.markdown("""
            <div style="
                text-align: center; 
                max-width: 450px;       /* Limits the width so it's a neat card */
                margin: 20px auto 0 auto; /* Centers it perfectly */
                padding: 20px; 
                background: rgba(255, 193, 7, 0.08); 
                border-radius: 8px; 
                border: 1px dashed #ffc107;
            ">
                <h2 style="color: #ffc107; margin: 0; font-size: 2rem;">4.1×</h2>
                <p style="color: #ffffff; margin: 8px 0 0 0; font-size: 1rem;">
                    From <b>26.59 µg/m³</b> (Western Balkans) down to <b>6.49 µg/m³</b> (Nordics)
                </p>
            </div>
            """, unsafe_allow_html=True)

    # =========================================================
    # 2: Country ranking
    # =========================================================
    with st.expander("Country ranking", expanded=False):
        country_means = (df.groupby(["country", "region"])["pm25"]
                         .mean().round(2).reset_index()
                         .sort_values("pm25", ascending=False))

        fig = px.bar(country_means, x="pm25", y="country", orientation="h",
                     color="region", color_discrete_map=region_colors,
                     text="pm25", height=650,
                     category_orders={"country": country_means["country"].tolist()[::-1]})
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
                         range=[0, country_means["pm25"].max() * 1.15],
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

    # =========================================================
    # 3: City ranking
    # =========================================================
    with st.expander("City ranking", expanded=False):
        station_city_map = get_station_city_map(df_full)
        df_city = df.merge(station_city_map, on="station_id", how="left")
        df_city = df_city[df_city["distance_km"] <= 50]

        city_counts = df_city.groupby("city")["station_id"].nunique()
        valid_cities = city_counts[city_counts >= 3].index
        df_city = df_city[df_city["city"].isin(valid_cities)]

        # Group by city AND region so we keep the region for coloring
        filtered_city = (df_city.groupby(["city", "region"])["pm25"]
                         .mean().round(2).reset_index())
        filtered_city.columns = ["city", "region", "mean"]
        
        # Sort by mean (dirtiest to cleanest)
        filtered_city = filtered_city.sort_values("mean", ascending=False)
        
        # Make the chart taller dynamically based on the number of cities
        chart_height = max(600, len(filtered_city) * 22)

        # Plot all cities with region colors
        fig = px.bar(
            filtered_city, x="mean", y="city", orientation="h",
            color="region", color_discrete_map=region_colors,
            height=chart_height,
            # Reverse the category order so the highest value is at the top of the chart
            category_orders={"city": filtered_city["city"].tolist()[::-1]}
        )
        
        fig.update_traces(
            hovertemplate="<b>%{y}</b><br>%{x:.2f} µg/m³<extra></extra>",
            marker_line_width=0
        )
        
        # Add the WHO line
        fig.add_vline(x=5, line_dash="dash", line_color="#d62728", line_width=1.5)
        fig.add_annotation(
            x=5, xref="x", y=1.02, yref="paper",
            text="WHO · 5 µg/m³", showarrow=False,
            font=dict(color="#ff6b6b", size=11), xanchor="left"
        )
        
        fig.update_layout(
            margin=dict(l=0, r=60, t=40, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(
                orientation="h", 
                yanchor="bottom", y=1.02,
                xanchor="center", x=0.5,
                bgcolor="rgba(0,0,0,0)", 
                font=dict(size=10)
            )
        )
        
        # Set X-axis max dynamically based on the highest city, plus a little headroom
        x_max = filtered_city["mean"].max() * 1.15
        
        fig.update_xaxes(title="Mean PM2.5 (µg/m³)", range=[0, x_max], gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)", tickfont=dict(size=10))
        
        st.plotly_chart(fig, use_container_width=True)

    # =========================================================
    # 4: The Baseline Trap
    # =========================================================
    with st.expander("The Baseline Trap", expanded=False):
        we = df_full[
            (df_full["region"] == "Western Europe") &
            (df_full["station_type"] == "traffic")
        ]
        wb = df_full[
            (df_full["region"] == "Western Balkans") &
            (df_full["station_type"] == "background")
        ]

        we_mean = we["pm25"].mean() if len(we) else 0
        wb_mean = wb["pm25"].mean() if len(wb) else 0

        # ---- Bar chart ----
        bar_data = pd.DataFrame([
            {"Group": "Western Europe · Traffic",      "PM2.5": we_mean},
            {"Group": "Western Balkans · Background",  "PM2.5": wb_mean},
        ])

        fig_bar = px.bar(
            bar_data, x="PM2.5", y="Group", orientation="h",
            text="PM2.5", height=260,
            color="Group",
            color_discrete_map={
                "Western Europe · Traffic":     "#9467bd",
                "Western Balkans · Background": "#e377c2",
            },
        )
        fig_bar.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0,
        )
        fig_bar.update_layout(
            showlegend=False,
            margin=dict(l=0, r=80, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff", "size": 13},
        )
        fig_bar.update_xaxes(
            title="Mean PM2.5 (µg/m³)",
            range=[0, max(we_mean, wb_mean) * 1.25],
            gridcolor="rgba(255,255,255,0.08)",
        )
        fig_bar.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig_bar, use_container_width=True)

        # ---- Takeaway ----
        st.markdown(f"""
<div class="trap-takeaway">
    <b>Rural background stations in the Western Balkans average {wb_mean:.1f} µg/m³.
    Roadside traffic stations in Western Europe average {we_mean:.1f} µg/m³.</b><br>
    The rural Balkan stations read higher. Where you are matters more than what kind of station you are —
    regional-scale intervention outperforms station-scale fixes.
</div>
""", unsafe_allow_html=True)

    # =========================================================
    # 5: Monitoring network map
    # =========================================================
    with st.expander("Monitoring network map", expanded=False):
        # Hide the Mapbox/CARTO attribution logo
        st.markdown("""
        <style>
            .mapboxgl-ctrl-attrib, 
            .maplibregl-ctrl-attrib,
            .mapboxgl-ctrl-logo,
            .maplibregl-ctrl-logo {
                display: none !important;
            }
            .gradient-legend {
                background: rgba(255, 255, 255, 0.05);
                border-left: 4px solid #ffc107;
                padding: 12px 18px;
                border-radius: 4px;
                font-size: 0.9rem;
                color: #e0e0e0;
                margin-top: 10px;
                line-height: 1.5;
            }
            .gradient-legend b { color: #ffffff; }
        </style>
        """, unsafe_allow_html=True)

        # Toggle button to show/hide the gradient
        show_gradient = st.toggle("Show", value=False)

        station_avg = (df.groupby(["station_id", "region", "latitude", "longitude"])
                       .agg(avg_pm25=("pm25", "mean")).reset_index())
        
        # Map configuration
        fig_map = px.scatter_map(
            station_avg, lat="latitude", lon="longitude",
            color="avg_pm25", size="avg_pm25",
            color_continuous_scale="RdYlGn_r", size_max=12,
            zoom=2, center={"lat": 52, "lon": 15},
            map_style="carto-positron", height=520,
        )
        fig_map.update_coloraxes(cmin=5, cmax=22)

        # If the toggle is on, add the curved arrow and labels
        if show_gradient:
            import plotly.graph_objects as go
            
            # Draw the curved path
            fig_map.add_trace(go.Scattermap(
                lon=[-10, -5, 5, 15, 25, 30],
                lat=[50, 48, 47, 45, 42, 40],
                mode="lines",
                line=dict(width=4, color="#111111"),
                hoverinfo="skip",
                showlegend=False
            ))
            
            # Add the arrowhead at the end of the path
            fig_map.add_trace(go.Scattermap(
                lon=[31],
                lat=[39.5],
                mode="markers",
                marker=dict(size=18, color="#111111", symbol="triangle-right"),
                hoverinfo="skip",
                showlegend=False
            ))
            
            # Text labels
            fig_map.add_trace(go.Scattermap(
                lon=[-16, 36],
                lat=[48, 34],
                mode="text",
                text=["CLEANER WEST", "POLLUTED EAST"],
                textfont=dict(size=14, color="#8b0000", weight="bold"),
                hoverinfo="skip",
                showlegend=False
            ))

        st.plotly_chart(fig_map, use_container_width=True)

        # The Legend
        if show_gradient:
            st.markdown("""
            <div class="gradient-legend">
                <b>East–West Gradient:</b> As we move inland from the Atlantic coast, PM2.5 levels rise. 
                Western Europe benefits from strong maritime winds and an earlier shift away from coal. 
                Eastern Europe and the Balkans face a continental climate that traps winter pollution, 
                combined with continued reliance on solid fuels for heating.
            </div>
            """, unsafe_allow_html=True)

# =========================================================
# Tab WHEN
# =========================================================

def tab_when(df, df_full):
    st.markdown("""
<style>
    .tab-header { margin: 0 0 24px 0; }
    .tab-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
    .when-note {
        font-size: 0.88rem; color: #c0c0c0;
        line-height: 1.7; margin-top: 14px;
    }
    .when-note b { color: #ffffff; }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>When Does It Peak?</h1>
    <p class="subtitle">The long-term trend, and the seasonal spikes hidden within it.</p>
</div>
""", unsafe_allow_html=True)

    # =========================================================
    # 1: Year-over-year trend (MACRO)
    # =========================================================
    with st.expander("Year-over-year trend (2015–2023)", expanded=True):
        yearly = df.groupby(["region", "year"])["pm25"].mean().reset_index()
        yearly.columns = ["Region", "Year", "PM2.5"]
        yearly = yearly.sort_values(["Region", "Year"])

        years = sorted(yearly["Year"].unique())
        regions = sorted(yearly["Region"].unique())
        first_year = years[0]

        fig = go.Figure()

        # Base traces: Only show 2015 initially
        for region in regions:
            region_data = yearly[(yearly["Region"] == region) & (yearly["Year"] == first_year)]
            fig.add_trace(go.Scatter(
                x=region_data["Year"],
                y=region_data["PM2.5"],
                mode="lines+markers",
                name=region,
                line=dict(color=region_colors[region], width=2.5),
                marker=dict(size=7),
                hovertemplate=f"<b>{region}</b><br>Year %{{x}}: %{{y:.1f}} µg/m³<extra></extra>"
            ))

        # Animation frames (Accumulate data year by year)
        frames = []
        for year in years:
            frame_data = []
            for region in regions:
                region_data = yearly[(yearly["Region"] == region) & (yearly["Year"] <= year)]
                frame_data.append(go.Scatter(
                    x=region_data["Year"],
                    y=region_data["PM2.5"]
                ))
            frames.append(go.Frame(data=frame_data, name=str(year)))

        fig.frames = frames

        # Play button and Layout
        fig.update_layout(
            updatemenus=[dict(
                type="buttons",
                showactive=False,
                x=0.05, y=-0.18, xanchor="left", yanchor="top", 
                buttons=[dict(
                    label="▶ Play the 9-year trend",
                    method="animate",
                    args=[None, dict(frame=dict(duration=400, redraw=True), fromcurrent=True, transition=dict(duration=400))]
                )]
            )],
            margin=dict(l=0, r=20, t=10, b=100),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )
        
        # Lock the axes
        fig.update_xaxes(dtick=1, title="Year",
                         range=[2014.5, 2023.5], 
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="PM2.5 (µg/m³)",
                         range=[0, 48], 
                         gridcolor="rgba(255,255,255,0.08)")
        
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        <div style="
            background: rgba(255, 255, 255, 0.05);
            border-left: 4px solid #ffc107;
            padding: 12px 18px;
            border-radius: 4px;
            font-size: 0.9rem;
            color: #e0e0e0;
            margin-top: 10px;
            line-height: 1.5;
        ">
            <b>Progress, but not enough:</b> The Western Balkans halved their PM2.5 levels since 2017—a massive achievement proving policy works. But at 21 µg/m³, they remain <b>four times</b> the WHO guideline. The pace is too slow; we need targeted interventions.
        </div>
        """, unsafe_allow_html=True)

    # =========================================================
    # 2: Seasonal curves (MICRO)
    # =========================================================
    with st.expander("Seasonal curves by region (The Close-Up)", expanded=False):
        regimes = {
            "All regions":                list(region_colors.keys()),
            "Extreme winter peaks":       ["Western Balkans", "Southeastern Europe", "Eastern Europe"],
            "Moderate winter":            ["Central Europe", "Southern Europe", "Western Europe"],
            "Low & stable":               ["Nordics", "Iberia"],
        }

        choice = st.radio(
            "Regime",
            list(regimes.keys()),
            horizontal=True,
            label_visibility="collapsed",
            key="when_regime",
        )
        visible_regions = set(regimes[choice])

        seasonal = df.groupby(["region", "month"])["pm25"].mean().reset_index()
        seasonal.columns = ["Region", "Month", "PM2.5"]

        fig = go.Figure()
        for region in region_colors.keys():
            r_data = seasonal[seasonal["Region"] == region].sort_values("Month")
            if len(r_data) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=r_data["Month"],
                y=r_data["PM2.5"],
                mode="lines+markers",
                name=region,
                line=dict(color=region_colors[region], width=2.5),
                marker=dict(size=7),
                visible=(region in visible_regions),
                hovertemplate=f"<b>{region}</b><br>Month %{{x}}: %{{y:.1f}} µg/m³<extra></extra>",
            ))

        if len(seasonal) > 0:
            y_max = float(seasonal["PM2.5"].max()) * 1.10
        else:
            y_max = 60.0

        fig.update_layout(
            height=440,
            margin=dict(l=0, r=20, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="center", x=0.5,
                        bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )
        fig.update_xaxes(dtick=1, title="Month", range=[0.5, 12.5],
                         gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="PM2.5 (µg/m³)", range=[0, y_max],
                         gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        <div style="
            background: rgba(255, 255, 255, 0.05);
            border-left: 4px solid #ffc107;
            padding: 12px 18px;
            border-radius: 4px;
            font-size: 0.9rem;
            color: #e0e0e0;
            margin-top: 10px;
            line-height: 1.5;
        ">
            <b>Different profiles:</b> The timing of the peak completely changes the policy response. 
            What works to clear the air in a Balkan January won't work for the Nordic baseline. 
            This means completely different intervention calendars.
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# Tab WHY
# =========================================================

def tab_why(df_full):
    import pandas as pd
    from pathlib import Path
    import plotly.graph_objects as go
    from scipy import stats

    st.markdown("""
<style>
    .tab-header { margin: 0 0 24px 0; }
    .tab-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
    .chem-note {
        font-size: 0.88rem; color: #c0c0c0;
        line-height: 1.7; margin-top: 14px;
    }
    .chem-note b { color: #ffffff; }
    .phys-note {
        font-size: 0.88rem; color: #c0c0c0;
        line-height: 1.7; margin-top: 14px;
    }
    .phys-note b { color: #ffffff; }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>Why Is It Worst There?</h1>
    <p class="subtitle">The chemical fingerprints and physical mechanisms behind the pollution.</p>
</div>
""", unsafe_allow_html=True)

    @st.cache_data
    def load_pollutants():
        try:
            return pd.read_sql(
                "SELECT region, pm25, pm10, no2, o3, so2, month FROM pm25_monthly_ext",
                get_engine(),
            )
        except (OperationalError, InterfaceError, KeyError):
            df = pd.read_csv("app_data/pm25_monthly_ext.csv")
            return df[["region", "pm25", "pm10", "no2", "o3", "so2", "month"]]
    df_pol = load_pollutants()

    @st.cache_data
    def load_weather():
        try:
            return pd.read_sql(
                "SELECT region, month, year, pm25, temp_mean, blh_mean, wind_mean, "
                "precip_sum, pressure_mean FROM pm25_with_weather_ext",
                get_engine(),
            )
        except (OperationalError, InterfaceError, KeyError):
            df = pd.read_csv("app_data/pm25_with_weather_ext.csv")
            return df[["region", "month", "year", "pm25", "temp_mean", "blh_mean",
                       "wind_mean", "precip_sum", "pressure_mean"]]
    df_w = load_weather()

    # =========================================================
    # 1: Radar Chart
    # =========================================================
    with st.expander("Regional chemical fingerprints (radar)", expanded=True):
        import copy
        
        csv_path = Path("app_data/radar_ratios.csv")
        if not csv_path.exists():
            st.warning("Radar data not found at app_data/radar_ratios.csv")
        else:
            ratios_df = pd.read_csv(csv_path).set_index("region")
            
            selected_regions = [
                "Nordics", "Central Europe", "Western Europe", "Southern Europe", 
                "Eastern Europe", "Southeastern Europe", "Western Balkans", "Iberia"
            ]

            pollutants = [
                ("PM2.5", "pm25"), ("PM10", "pm10"), ("NO₂", "no2"), 
                ("O₃", "o3"), ("SO₂", "so2"),
            ]
            theta_labels = [label for label, _ in pollutants]

            def hex_to_rgba(hex_color, alpha=0.20):
                h = hex_color.lstrip("#")
                r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                return f"rgba({r},{g},{b},{alpha})"

            fig = go.Figure()

            # 1. EU Average (Starts at 0)
            fig.add_trace(go.Scatterpolar(
                r=[0, 0, 0, 0, 0, 0], 
                theta=theta_labels + [theta_labels[0]],
                mode="lines", line=dict(color="rgba(255,255,255,0.45)", width=1.5, dash="dash"),
                name="EU average", hoverinfo="skip", showlegend=False,
            ))

            # 2. Regions (Start at 0, but keep their styling)
            for region in selected_regions:
                if region not in ratios_df.index: continue
                row = ratios_df.loc[region]
                r_values = [float(row[col]) for _, col in pollutants]
                r_closed = r_values + [r_values[0]]
                theta_closed = theta_labels + [theta_labels[0]]

                fig.add_trace(go.Scatterpolar(
                    r=[0, 0, 0, 0, 0, 0], 
                    theta=theta_closed, fill="toself", name=region,
                    line=dict(color=region_colors[region], width=2.5),
                    fillcolor=hex_to_rgba(region_colors[region], 0.22),
                    hovertemplate=f"<b>{region}</b><br>%{{theta}}: %{{r:.2f}}× EU avg<extra></extra>",
                    visible="legendonly",
                ))

            # 3. Create Animation Frames
            frames = []
            steps = 10
            for step in range(1, steps + 1):
                frame_data = []
                
                # Frame for EU Average
                eu_trace = copy.deepcopy(fig.data[0])
                eu_trace.r = [1 * (step / steps) for _ in range(6)]
                frame_data.append(eu_trace)
                
                # Frames for Regions
                for i, region in enumerate(selected_regions):
                    if region not in ratios_df.index: continue
                    row = ratios_df.loc[region]
                    r_values = [float(row[col]) for _, col in pollutants]
                    r_closed = r_values + [r_values[0]]
                    
                    reg_trace = copy.deepcopy(fig.data[i+1])
                    reg_trace.r = [val * (step / steps) for val in r_closed]
                    frame_data.append(reg_trace)
                
                frames.append(go.Frame(data=frame_data, name=str(step)))
                
            fig.frames = frames

            # 4. Play Button and Layout
            fig.update_layout(
                updatemenus=[dict(
                    type="buttons", 
                    showactive=False, 
                    x=1.05, y=-0.1, 
                    xanchor="left", yanchor="top",
                    buttons=[dict(
                        label="▶ Draw",
                        method="animate",
                        args=[None, dict(frame=dict(duration=60, redraw=True), fromcurrent=True, transition=dict(duration=60))]
                    )]
                )],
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
                legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.05,
                            bgcolor="rgba(0,0,0,0)", font=dict(color="#e8e8e8", size=11)),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=40, r=180, t=20, b=20), 
                height=540,
            )
            
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("""
            <div style="
                background: rgba(255, 255, 255, 0.05);
                border-left: 4px solid #ffc107;
                padding: 12px 18px;
                border-radius: 4px;
                font-size: 0.9rem;
                color: #e0e0e0;
                margin-top: 10px;
                line-height: 1.5;
            ">
                <b>How to use this:</b> Click <b>▶ Draw the shapes</b> to start the animation. 
                Then click any region in the legend on the right to reveal its chemical fingerprint. 
                The dashed circle represents the European average (1.0).
            </div>
            """, unsafe_allow_html=True)

    # =========================================================
    # 2: Dust Fingerprint
    # =========================================================
    with st.expander("Dust fingerprint (PM10/PM2.5 ratio)", expanded=False):
        df_dust = df_pol.dropna(subset=["pm10", "pm25"]).copy()
        df_dust["dust_ratio"] = df_dust["pm10"] / df_dust["pm25"].replace(0, float("nan"))

        # ---- Annual Bar Chart ----
        st.markdown("###### Annual average — which regions cross the threshold?")
        annual = (df_dust.groupby("region")["dust_ratio"]
                  .mean().round(2).sort_values(ascending=True).reset_index())
        annual.columns = ["Region", "Ratio"]

        fig_ann = px.bar(annual, x="Ratio", y="Region", orientation="h", height=380, text="Ratio",
                         color="Ratio", color_continuous_scale=["#1f77b4", "#1f77b4", "#d62728", "#d62728"], range_color=[1.4, 2.6])
        fig_ann.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False, marker_line_width=0)
        fig_ann.add_vline(x=2.0, line_dash="dash", line_color="#d62728", line_width=1.5)
        fig_ann.update_layout(showlegend=False, coloraxis_showscale=False, margin=dict(l=0, r=60, t=10, b=0),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#ffffff"})
        fig_ann.update_xaxes(title="Annual PM10 / PM2.5 ratio", range=[0, annual["Ratio"].max() * 1.18], gridcolor="rgba(255,255,255,0.08)")
        fig_ann.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig_ann, use_container_width=True)

        # ---- Monthly Pattern with Toggle ----
        st.markdown("###### Monthly pattern")
        
        # The Toggle Button
        dust_view = st.radio(
            "View",
            ["Regions crossing 2.0", "Regions staying below 2.0"],
            horizontal=True,
            label_visibility="collapsed",
            key="dust_view_toggle"
        )
        
        # Define the groups
        crossing_regions = ["Nordics", "Southeastern Europe", "Iberia", "Western Europe", "Southern Europe"]
        below_regions = ["Western Balkans", "Central Europe", "Eastern Europe"]
        
        selected_regions = crossing_regions if dust_view == "Regions crossing 2.0" else below_regions
        
        # Filter the data
        dust = (df_dust.groupby(["region", "month"])["dust_ratio"].mean().round(2).reset_index())
        dust.columns = ["Region", "Month", "Ratio"]
        dust = dust[dust["Region"].isin(selected_regions)]

        # Draw the chart
        fig = px.line(dust, x="Month", y="Ratio", color="Region", markers=True, color_discrete_map=region_colors, height=420)
        fig.add_hline(y=2.0, line_dash="dash", line_color="#d62728", line_width=1.5,
                      annotation_text="Dust threshold (2.0)", annotation_position="bottom right",
                      annotation_font_color="#ff6b6b", annotation_font_size=11)
        fig.update_layout(margin=dict(l=0, r=20, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font={"color": "#ffffff"}, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)", font=dict(size=10)))
        fig.update_xaxes(dtick=1, title="Month", gridcolor="rgba(255,255,255,0.08)")
        
        # Lock the Y-axis so the 2.0 line is always visible and the scale doesn't jump
        fig.update_yaxes(title="PM10 / PM2.5 ratio", range=[1.2, 3.8], gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        # ---- The Explainer Note ----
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

    # =========================================================
    # 3: Weather correlations
    # =========================================================
    with st.expander("Weather correlations with PM2.5", expanded=False):
        weather_vars = ["temp_mean", "blh_mean", "precip_sum", "wind_mean", "pressure_mean"]
        rows = []
        for col in weather_vars:
            sub = df_w[["pm25", col]].dropna()
            rho, p = stats.spearmanr(sub["pm25"], sub[col])
            rows.append({"Variable": col.replace("_mean", "").replace("_sum", ""), "Spearman ρ": round(rho, 3), "p-value": f"{p:.1e}"})
        corr_df = pd.DataFrame(rows).sort_values("Spearman ρ")
        fig = px.bar(corr_df, x="Spearman ρ", y="Variable", orientation="h", text="Spearman ρ", height=320, color="Spearman ρ", color_continuous_scale="RdBu", range_color=[-0.4, 0.4])
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False, marker_line_width=0)
        fig.add_vline(x=0, line_color="rgba(255,255,255,0.3)", line_width=1)
        fig.update_layout(showlegend=False, coloraxis_showscale=False, margin=dict(l=0, r=60, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#ffffff"})
        fig.update_xaxes(title="Spearman ρ (negative = higher value → lower PM2.5)", range=[-0.45, 0.15], gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="", gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="phys-note">
<b>Temperature</b> (−0.32) is the strongest weather signal — cold days drive both heating demand and shallower mixing layers. <b>BLH</b> (−0.30) is close behind. <b>Precipitation</b> removes particles (−0.22). <b>Wind</b> is weak (−0.07) — the ERA5 grid average smooths out local turbulence. <b>Pressure</b> is essentially flat (+0.02).<br><br>
All correlations are statistically significant (n = 82,754), but with a sample this large even tiny effects reach significance. The <b>magnitude</b> of ρ is the reliable guide.
</div>
""", unsafe_allow_html=True)

    # =========================================================
    # 4: Seasonal Opposition (Physics)
    # =========================================================
    with st.expander("The Seasonal Opposition (Weather vs PM2.5)", expanded=False):
        seasonal_weather = df_w.groupby("month")[["temp_mean", "blh_mean", "pm25", "precip_sum"]].mean().reset_index()
        def normalize(series): return (series - series.min()) / (series.max() - series.min())
        seasonal_weather["temp_norm"] = normalize(seasonal_weather["temp_mean"])
        seasonal_weather["blh_norm"] = normalize(seasonal_weather["blh_mean"])
        seasonal_weather["pm25_norm"] = normalize(seasonal_weather["pm25"])
        seasonal_weather["precip_norm"] = normalize(seasonal_weather["precip_sum"])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=seasonal_weather["month"], y=seasonal_weather["pm25_norm"], mode="lines+markers", name="PM2.5", line=dict(color="#d62728", width=3), marker=dict(size=8), customdata=seasonal_weather["pm25"], hovertemplate="Month %{x}<br><b>PM2.5: %{customdata:.1f} µg/m³</b><extra></extra>"))
        fig.add_trace(go.Scatter(x=seasonal_weather["month"], y=seasonal_weather["temp_norm"], mode="lines+markers", name="Temperature", line=dict(color="#ff7f0e", width=2.5, dash="dash"), marker=dict(size=7), customdata=seasonal_weather["temp_mean"], hovertemplate="Month %{x}<br>Temp: %{customdata:.1f} °C<extra></extra>"))
        fig.add_trace(go.Scatter(x=seasonal_weather["month"], y=seasonal_weather["blh_norm"], mode="lines+markers", name="Boundary Layer Height", line=dict(color="#2ca02c", width=2.5, dash="dot"), marker=dict(size=7), customdata=seasonal_weather["blh_mean"], hovertemplate="Month %{x}<br>BLH: %{customdata:.0f} m<extra></extra>"))
        fig.add_trace(go.Scatter(x=seasonal_weather["month"], y=seasonal_weather["precip_norm"], mode="lines+markers", name="Precipitation", line=dict(color="#17becf", width=2.5, dash="dashdot"), marker=dict(size=7), customdata=seasonal_weather["precip_sum"], hovertemplate="Month %{x}<br>Precip: %{customdata:.1f} mm<extra></extra>"))

        fig.update_layout(height=440, margin=dict(l=0, r=20, t=10, b=60), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#ffffff"}, legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)", font=dict(size=11)))
        fig.update_xaxes(dtick=1, title="Month", gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(title="Normalized Scale (0 = lowest, 1 = highest)", range=[-0.05, 1.05], gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
<div class="phys-note">
<b>Read the shapes, not the numbers.</b> All four series are scaled from 0 to 1 so their curves can be compared directly.<br><br>
When <b>PM2.5 (red)</b> peaks in winter, <b>temperature (orange)</b> and <b>boundary layer height (green)</b> hit their lowest points. <b>Precipitation (blue)</b> also peaks in winter — acting as a natural scrubber — but the collapse of the mixing layer and the surge in heating emissions overwhelm the rain's ability to clean the air. That's not coincidence — it's physics.
</div>
""", unsafe_allow_html=True)

    # =========================================================
    # 5: Regional Source Profiles
    # =========================================================
    with st.expander("Regional Source Profiles — Why is it worst there?", expanded=False):
        st.markdown("""
        <style>
            /* The Slide-In Animation */
            @keyframes slideInLeft {
                from { opacity: 0; transform: translateX(-20px); }
                to { opacity: 1; transform: translateX(0); }
            }
            
            .source-table {
                width: 100%;
                border-collapse: collapse;
                font-size: 0.9rem;
                color: #e0e0e0;
            }
            .source-table th {
                text-align: left;
                padding: 10px 14px;
                border-bottom: 1px solid rgba(255,255,255,0.1);
                color: #999;
                font-size: 0.8rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }
            .source-table td {
                padding: 12px 14px;
                border-bottom: 1px solid rgba(255,255,255,0.05);
                vertical-align: top;
                line-height: 1.5;
            }
            .source-table td.region {
                font-weight: 700;
                white-space: nowrap;
            }
            
            /* Apply animation to table rows */
            .source-table tbody tr {
                animation: slideInLeft 1.0s ease-out forwards;
                opacity: 0;
            }
            
            /* Stagger the animation for each row */
            .source-table tbody tr:nth-child(1) { animation-delay: 0.3s; }
            .source-table tbody tr:nth-child(2) { animation-delay: 0.5s; }
            .source-table tbody tr:nth-child(3) { animation-delay: 0.7s; }
            .source-table tbody tr:nth-child(4) { animation-delay: 0.9s; }
            .source-table tbody tr:nth-child(5) { animation-delay: 1.1s; }
            .source-table tbody tr:nth-child(6) { animation-delay: 1.3s; }
            .source-table tbody tr:nth-child(7) { animation-delay: 1.5s; }
            .source-table tbody tr:nth-child(8) { animation-delay: 1.7s; }
        </style>

        <div style="font-size: 0.95rem; color: #c0c0c0; margin-bottom: 16px;">
            While the continent shares the same physics, the <b>root cause</b> of the PM2.5 spikes changes drastically by region. 
            Here is the primary driver for each region's pollution profile.
        </div>
        
        <table class="source-table">
            <thead>
                <tr>
                    <th>Region</th>
                    <th>Primary Driver (The "Why")</th>
                    <th>Physical / Geographic Trap</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td class="region" style="color:#e377c2;">Western Balkans</td>
                    <td>Lignite coal power plants & winter residential heating (wood/coal/waste).</td>
                    <td>Deep mountain valleys (Sarajevo, Skopje) trap winter inversions like a bowl.</td>
                </tr>
                <tr>
                    <td class="region" style="color:#8c564b;">Southeastern Europe</td>
                    <td>Low-grade lignite power & maritime shipping. Transboundary dust.</td>
                    <td>Coastal straits (Istanbul) combine with land-sea breezes to stagnate ship exhaust.</td>
                </tr>
                <tr>
                    <td class="region" style="color:#d62728;">Eastern Europe</td>
                    <td>~80% from residential coal/wood boilers & illegal waste burning.</td>
                    <td>Continental climate with low wind speeds and severe temperature inversions.</td>
                </tr>
                <tr>
                    <td class="region" style="color:#1f77b4;">Central Europe</td>
                    <td>Residential wood/coal heating and dense traffic.</td>
                    <td>Winter temperature inversions trap the heating smoke low to the ground.</td>
                </tr>
                <tr>
                    <td class="region" style="color:#17becf;">Southern Europe</td>
                    <td>Biomass heating in winter. Intense traffic and marine NO₂ year-round.</td>
                    <td>Valley bowls trap winter smoke; intense summer sun "cooks" traffic into Ozone.</td>
                </tr>
                <tr>
                    <td class="region" style="color:#9467bd;">Western Europe</td>
                    <td>Heavy diesel freight (trucks) and commercial logistics.</td>
                    <td>Spring weather traps pollutants, creating a long-lasting NO₂ plateau.</td>
                </tr>
                <tr>
                    <td class="region" style="color:#ff7f0e;">Iberia</td>
                    <td>Saharan dust (SAL) blowing north. Local urban emissions.</td>
                    <td>Stagnant, hot summer air masses trap dust and cook local emissions into ozone.</td>
                </tr>
                <tr>
                    <td class="region" style="color:#2ca02c;">Nordics</td>
                    <td>Non-exhaust emissions (NEEs) from studded winter tires.</td>
                    <td>Spring road dust resuspension as tires grind the asphalt.</td>
                </tr>
            </tbody>
        </table>
        """, unsafe_allow_html=True)

# =========================================================
# Tab MODEL
# =========================================================

def tab_model(df_full):
    import pandas as pd
    import plotly.graph_objects as go

    st.markdown("""
<style>
    .tab-header { margin: 0 0 20px 0; }
    .tab-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.2rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
</style>
<div class="tab-header">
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
            cliponaxis=False,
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
    with st.expander("Know the Limits — and the Next Data Layer", expanded=False):
        st.markdown("""
<style>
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
</style>
""", unsafe_allow_html=True)

        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("""
<div class="limits-column">
    <h3 style="color:#d62728;">Current limits</h3>
    <ul class="limits-list">
        <li><span class="num">01</span><span class="text"><b>Monthly averages smooth daily spikes.</b> Temperature inversions, dust episodes and wildfire smoke are averaged away.</span></li>
        <li><span class="num">02</span><span class="text"><b>Extreme events are underestimated.</b> The model under-predicts the worst pollution by ~5.3 µg/m³ on average.</span></li>
        <li><span class="num">03</span><span class="text"><b>Station mix varies by region.</b> Iberia has 27% industrial stations; Eastern Europe has 86% background.</span></li>
        <li><span class="num">04</span><span class="text"><b>Feature importance is not causation.</b> The model finds associations — not what would happen if we intervened.</span></li>
    </ul>
</div>
""", unsafe_allow_html=True)

        with col_right:
            st.markdown("""
<div class="limits-column">
    <h3 style="color:#2ca02c;">Next data layer</h3>
    <ul class="limits-list">
        <li><span class="num">01</span><span class="text"><b>Hourly meteorology.</b> Daily inversions drive daily spikes — monthly data can't see them.</span></li>
        <li><span class="num">02</span><span class="text"><b>Emission inventories.</b> Actual traffic, industry and heating activity — instead of location as a proxy.</span></li>
        <li><span class="num">03</span><span class="text"><b>Satellite aerosol data.</b> MODIS or Sentinel-5P for continuous coverage beyond the station network.</span></li>
        <li><span class="num">04</span><span class="text"><b>Wildfire and dust records.</b> The missing driver behind Iberian summer spikes and Balkan coal events.</span></li>
    </ul>
</div>
""", unsafe_allow_html=True)

        st.markdown(
            '<div style="margin-top: 20px; padding: 16px; background: rgba(255,255,255,0.03); border-left: 4px solid #17becf; border-radius: 4px; font-size: 0.9rem; color: #c0c0c0; text-align: center;">'
            'The analysis is <b>decision support</b> — not causal proof. Every finding is a pattern in the data, not a guarantee about the future.'
            '</div>',
            unsafe_allow_html=True,
        )
    
# =========================================================
# Tab RECOMMENDATIONS
# =========================================================

def section_recommendations():
    st.markdown("""
<style>
    .section-header { margin: 0 0 28px 0; }
    .section-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .section-header h1 {
        font-size: 2.2rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .section-header .subtitle {
        font-size: 1rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
    
    /* The Slide-In Animation */
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-20px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    .rec-table { width: 100%; border-collapse: collapse; margin: 0 0 26px 0; }
    .rec-table th {
        text-align: left; font-size: 0.78rem; font-weight: 600;
        letter-spacing: 0.08em; text-transform: uppercase;
        color: #c0c0c0; padding: 8px 14px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .rec-table td {
        padding: 14px; font-size: 0.92rem; color: #cfcfcf;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        vertical-align: top; line-height: 1.5;
    }
    .rec-table td.region { font-weight: 700; white-space: nowrap; }
    .rec-table td.timing {
        color: #ffc107; font-size: 0.85rem;
        font-weight: 600; white-space: nowrap;
    }
    .rec-table td.evidence { color: #c0c0c0; font-size: 0.85rem; }
    
    /* Apply animation to table rows */
    .rec-table tbody tr {
        animation: slideInLeft 0.6s ease-out forwards;
        opacity: 0;
    }
    
    /* Stagger the animation for each row */
    .rec-table tbody tr:nth-child(1) { animation-delay: 0.2s; }
    .rec-table tbody tr:nth-child(2) { animation-delay: 0.4s; }
    .rec-table tbody tr:nth-child(3) { animation-delay: 0.6s; }
    .rec-table tbody tr:nth-child(4) { animation-delay: 0.8s; }
    .rec-table tbody tr:nth-child(5) { animation-delay: 1.0s; }
    .rec-table tbody tr:nth-child(6) { animation-delay: 1.2s; }
    .rec-table tbody tr:nth-child(7) { animation-delay: 1.4s; }
    .rec-table tbody tr:nth-child(8) { animation-delay: 1.6s; }

    .decision-support {
        margin-top: 10px; padding: 18px 24px;
        background: rgba(255, 255, 255, 0.04);
        border-left: 4px solid #17becf; border-radius: 4px;
        font-size: 0.95rem; color: #cfcfcf; line-height: 1.6;
    }
    .decision-support b { color: #ffffff; }
</style>
<div class="section-header">
    <div class="accent"></div>
    <h1>Different Priorities, One Continent</h1>
    <p class="subtitle">A region-specific playbook — what to do, and when to act.</p>
</div>
""", unsafe_allow_html=True)

    recs = [
        ("Western Balkans",      "#e377c2", "Phase out lignite coal; subsidize clean heating",        "Nov–Feb · peak Jan",       "Coal signature (SO₂ 3.5×)"),
        ("Southeastern Europe",  "#8c564b", "Install desulfurization filters; enforce ship controls",   "Nov–Jan · peak Nov",       "Lignite + maritime NO₂"),
        ("Eastern Europe",       "#d62728", "Boiler replacement programs; enforce waste-burning bans",  "Dec–Feb · peak Jan",       "80% residential heating"),
        ("Southern Europe",      "#17becf", "Winter biomass standards; summer traffic for Ozone",       "Dec–Feb · peak Dec",       "Valley traps + Ozone"),
        ("Central Europe",       "#1f77b4", "Clean heating incentives; low-emission traffic zones",      "Dec–Feb · peak Feb",       "Winter heating inversions"),
        ("Western Europe",       "#9467bd", "Heavy freight electrification; logistics optimization",     "Mar–Apr · April plateau",  "Diesel freight plateau"),
        ("Iberia",               "#ff7f0e", "Early-warning dust alerts; local urban traffic controls",  "Jun–Aug · summer dust",    "Saharan dust + Ozone"),
        ("Nordics",              "#2ca02c", "Tire regulations (studded); street sweeping schedules",     "April · road-dust spike",  "Non-exhaust road dust"),
    ]

    rows_html = ""
    for region, color, action, timing, evidence in recs:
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
        'The model and analysis act as <b>decision support</b> — not a replacement for local emissions inventories. '
        'By matching the specific chemical signature and physical trap of each region to its own intervention calendar, '
        'policymakers can target funding where it will actually clear the air.'
        '</div>',
        unsafe_allow_html=True,
    )

# ===========================================================================
# Tab HOME
# ===========================================================================

def show_hero():
    st.markdown("""
<style>
    .dash-hero {
        position: relative;
        min-height: 70vh;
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
        overflow: hidden;
        background-color: #0a0d14;
        background-image:
            radial-gradient(ellipse 60% 55% at 18% 25%, rgba(44, 160, 44, 0.32), transparent 70%),
            radial-gradient(ellipse 55% 50% at 82% 20%, rgba(255, 193, 7, 0.24), transparent 70%),
            radial-gradient(ellipse 70% 55% at 50% 95%, rgba(214, 39, 40, 0.22), transparent 70%),
            radial-gradient(ellipse 50% 60% at 92% 70%, rgba(23, 190, 207, 0.20), transparent 70%),
            linear-gradient(180deg, #080b11 0%, #0f131b 55%, #080b11 100%);
    }
    .dash-hero::after {
        content: '';
        position: absolute;
        inset: 0;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
        opacity: 0.09;
        mix-blend-mode: screen;
        pointer-events: none;
        z-index: 0;
    }
    .dash-hero > * { position: relative; z-index: 1; }
    .dash-hero .accent-bar {
        width: 320px; height: 6px;
        margin: 0 0 55px 0;
        border-radius: 3px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
    }
    .dash-hero h1 {
        font-size: 4rem; font-weight: 800;
        letter-spacing: -0.03em; color: #ffffff;
        margin: 0 0 20px 0; line-height: 1.05;
        text-shadow: 0 2px 30px rgba(0,0,0,0.7);
    }
    .dash-hero h2 {
        font-size: 1.5rem; font-weight: 400;
        color: #cfcfcf; margin: 0 0 40px 0;
        letter-spacing: 0.015em;
        text-shadow: 0 1px 14px rgba(0,0,0,0.7);
    }
    .dash-hero .author {
        font-size: 1.1rem; color: #f0f0f0;
        margin: 0; font-weight: 500;
        text-shadow: 0 1px 10px rgba(0,0,0,0.7);
    }
    .dash-hero .author span { color: #9a9a9a; font-weight: 400; }
</style>

<div class="dash-hero">
    <div class="accent-bar"></div>
    <h1>Air Quality Across Europe</h1>
    <h2>An End-to-End Analysis of Fine Particulate Matter Pollution </h2>
    <p class="author">Ana Preto <span>— Ironhack Data Analytics Bootcamp, October 2026</span></p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# Tab BRIEF
# =========================================================

def section_brief():
    st.markdown("""
<style>
    /* Remove Streamlit's default top padding for this specific section */
    [data-testid="stAppViewBlockContainer"]:has(.st-key-brief_center) {
        padding-top: 1rem !important;
    }

    /* Center the container vertically */
    .st-key-brief_center {
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: calc(100vh - 25rem);
    }

    .tab-header { margin: 0 0 40px 0; }
    .tab-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.6rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1.1rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
    .question-line {
        font-size: 1.35rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 28px 0;
        line-height: 1.35;
        letter-spacing: -0.01em;
    }
    .question-line .q-word {
        color: #ffc107;
        margin-right: 8px;
    }
</style>
""", unsafe_allow_html=True)

    # This container centers everything vertically
    with st.container(key="brief_center"):

        st.markdown("""
<div class="tab-header">
    <div class="accent"></div>
    <h1>The Brief</h1>
    <p class="subtitle">Why this project exists — and the three questions it answers.</p>
</div>
""", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### The Client")
            st.markdown(
                "A **European air quality policy team** — modeled on the "
                "European Environment Agency and national environmental agencies."
            )
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("#### The Goal")
            st.markdown(
                "Identify **where**, **when**, and **why** fine particulate "
                "pollution is worst — **the pollutant with the largest health "
                "burden in Europe** — to prioritize intervention funding and "
                "design region-specific policies."
            )

        with col2:
            # Keeping the questions pushed to the right
            st.markdown("""
<div style="padding-left: 140px; margin-top: 10px;">
    <div class="question-line"><span class="q-word">WHERE</span> is the problem worst?</div>
    <div class="question-line"><span class="q-word">WHEN</span> does it peak?</div>
    <div class="question-line"><span class="q-word">WHY</span> is it worst there?</div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# Tab DATA
# =========================================================

def section_data():
    st.markdown("""
<style>
    /* Remove Streamlit's default top padding */
    [data-testid="stAppViewBlockContainer"]:has(.st-key-data_center) {
        padding-top: 1rem !important;
    }

    /* Center the container vertically */
    .st-key-data_center {
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: calc(100vh - 25rem); /* Changed from 14rem to 8rem to push it up */
    }

    .tab-header { margin: 0 0 32px 0; }
    .tab-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.6rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1.1rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
    .pipeline-line {
        margin: 26px 0 26px 0;
        padding: 18px 24px;
        background: rgba(255, 255, 255, 0.06);
        border-left: 4px solid #17becf;
        border-radius: 4px;
        font-size: 1.05rem;
        color: #e0e0e0;
        line-height: 1.5;
    }
    .pipeline-line .arrow { color: #999; margin: 0 8px; }
    .station-caption {
        margin: 22px 0 0 0;
        padding: 16px 22px;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 4px;
        font-size: 0.95rem;
        color: #e0e0e0;
        line-height: 1.6;
        text-align: center;
    }
    .station-caption b { color: #ffffff; }
    .scope-footer {
        margin-top: 22px;
        font-size: 0.88rem;
        color: #c0c0c0;
        letter-spacing: 0.03em;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

    with st.container(key="data_center"):

        st.markdown("""
<div class="tab-header">
    <div class="accent"></div>
    <h1>The Data</h1>
    <p class="subtitle">Two public sources — joined into a reproducible analytical pipeline.</p>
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

# =========================================================
# Tab GLOSSARY
# =========================================================

def section_glossary():
    import base64

    st.markdown("""
<style>
    .tab-header { margin: 0 0 26px 0; }
    .tab-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.4rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1.05rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
    .glossary-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 14px;
        margin-bottom: 26px;
    }
    .term-card {
        background: rgba(255, 255, 255, 0.035);
        border-left: 3px solid;
        border-radius: 5px;
        padding: 16px 18px;
    }
    .term-name {
        font-size: 1.05rem; font-weight: 700;
        margin: 0 0 8px 0; letter-spacing: 0.01em;
    }
    .term-desc {
        font-size: 0.88rem; color: #d0d0d0;
        line-height: 1.5; margin: 0;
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
        padding: 16px 20px 12px 20px;
    }
    .who-callout {
        background: rgba(255, 193, 7, 0.08);
        border-left: 3px solid #ffc107;
        border-radius: 5px;
        padding: 20px 22px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .who-label {
        font-size: 0.78rem; color: #ffc107;
        letter-spacing: 0.09em; font-weight: 600;
        margin-bottom: 10px; text-transform: uppercase;
    }
    .who-value {
        font-size: 1.8rem; font-weight: 800;
        color: #ffffff; margin: 0 0 8px 0; line-height: 1.1;
    }
    .who-note {
        font-size: 0.85rem; color: #d0d0d0;
        margin: 0; line-height: 1.5;
    }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>Six Terms</h1>
    <p class="subtitle">The vocabulary behind everything that follows.</p>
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

# =========================================================
# Tab REGIONS
# =========================================================

def section_regions():
    import base64
    from pathlib import Path

    st.markdown("""
<style>
    .tab-header { margin: 0 0 28px 0; }
    .tab-header .accent {
        width: 60px; height: 4px; border-radius: 2px;
        background: linear-gradient(90deg, #2ca02c, #ffc107, #ff7f0e, #d62728);
        margin-bottom: 22px;
    }
    .tab-header h1 {
        font-size: 2.4rem; font-weight: 800;
        letter-spacing: -0.02em; margin: 0 0 10px 0; line-height: 1.1;
    }
    .tab-header .subtitle {
        font-size: 1.05rem; color: #c0c0c0; margin: 0; font-weight: 400;
    }
</style>
<div class="tab-header">
    <div class="accent"></div>
    <h1>The Regions</h1>
    <p class="subtitle">22 countries, grouped into 8 regions for analysis</p>
</div>
""", unsafe_allow_html=True)

    col_map, col_list = st.columns([1.5, 1])

    with col_map:
        map_path = Path("reports/europe_map.png")
        if map_path.exists():
            map_b64 = base64.b64encode(map_path.read_bytes()).decode()
            st.markdown(
                f'<img src="data:image/png;base64,{map_b64}" style="width:100%; height:auto; max-height:450px; object-fit:contain; display:block; border-radius:6px;">',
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
                f'<div style="font-size:1.1rem; font-weight:700; margin:0 0 5px 0; line-height:1.2; color:{color};">{name}</div>'
                f'<div style="color:#d0d0d0; font-size:0.9rem; line-height:1.45; margin:0;">{countries}</div>'
                f'</div>'
            )

        st.markdown(f'<div style="display:grid; grid-template-columns: 1fr 1fr; column-gap:20px; row-gap:24px;">{cells_html}</div>', unsafe_allow_html=True)

# ===========================================================================
# MAIN DASHBOARD
# ===========================================================================

def explorer_mode():
    st.markdown("""
    <style>
        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0); }
        }
        [data-testid="stExpander"], .stPlotlyChart, [data-testid="stMetric"], [data-testid="stDataFrame"] {
            animation: fadeInUp 0.4s ease-out;
        }
    </style>
    """, unsafe_allow_html=True)
    # ---------- Sidebar navigation ----------
    st.sidebar.markdown("### Air Quality Europe")
    st.sidebar.caption(f"Data source: {data_source}")
    st.sidebar.markdown("---")

    sections = [
        "Home",
        "Brief",
        "Glossary",
        "Data",
        "Regions",
        "Where",
        "When",
        "Why",
        "Recommendations",
        "Model",
        "Prediction",
    ]

    active = st.sidebar.radio(
        "Section",
        sections,
        key="active_section",
        label_visibility="collapsed",
        index=0,
    )

    # ---------- Home: hero only ----------
    if active == "Home":
        show_hero()
        return

    # ---------- Filters (only for Where/When) ----------
    df = df_full
    if active in ("Where", "When"):
        with st.sidebar.expander("🔍 Filters", expanded=False):
            regions_available = sorted(df_full["region"].dropna().unique())
            region_choice = st.multiselect(
                "Region", regions_available, default=regions_available
            )
            year_range = st.slider(
                "Year range",
                int(df_full["year"].min()),
                int(df_full["year"].max()),
                (int(df_full["year"].min()), int(df_full["year"].max())),
            )
            stype_choice = st.multiselect(
                "Station type",
                sorted(df_full["station_type"].dropna().unique()),
                default=sorted(df_full["station_type"].dropna().unique()),
            )
            area_choice = st.multiselect(
                "Station area", ["urban", "suburban", "rural"],
                default=["urban", "suburban", "rural"],
            )

            st.markdown("---")
            st.caption(
                f"**Filtered:** {len(df_full[(df_full['region'].isin(region_choice)) & (df_full['year'].between(year_range[0], year_range[1])) & (df_full['station_type'].isin(stype_choice)) & (df_full['area_group'].isin(area_choice))]):,} rows"
            )

        df = df_full[
            (df_full["region"].isin(region_choice))
            & (df_full["year"].between(year_range[0], year_range[1]))
            & (df_full["station_type"].isin(stype_choice))
            & (df_full["area_group"].isin(area_choice))
        ].copy()

        if len(df) == 0:
            st.warning("No data matches the current filters.")
            st.stop()

    # ---------- Render the active section ----------
    if active == "Brief":
        section_brief()
    elif active == "Data":
        section_data()
    elif active == "Glossary":
        section_glossary()
    elif active == "Regions":        
        section_regions()
    elif active == "Where":
        tab_where(df, df_full)
    elif active == "When":
        tab_when(df, df_full)
    elif active == "Why":     
        tab_why(df_full)
    elif active == "Model":
        tab_model(df_full)
    elif active == "Recommendations":
        section_recommendations()
    elif active == "Prediction":
        tab_prediction()

# ===========================================================================
# RUN
# ===========================================================================

explorer_mode()

# Footer
st.markdown("---")
st.caption("Built with Streamlit · Data: EEA + ERA5 · Model: XGBoost (R² = 0.710)")