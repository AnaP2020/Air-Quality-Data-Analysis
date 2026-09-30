# src/generate_title_map.py
# Purpose: Generate a dark-themed Europe map for the title slide.
# Uses Plotly's built-in world geometry — no map tiles, no internet.

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import plotly.express as px
from src.db import get_engine

OUT_DIR = Path(__file__).parent.parent / "reports"
OUT_DIR.mkdir(exist_ok=True)
OUT_PATH = OUT_DIR / "europe_map.png"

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

print("Loading stations...")
engine = get_engine()
with engine.connect() as conn:
    df = pd.read_sql(
        "SELECT DISTINCT station_id, region, latitude, longitude "
        "FROM pm25_with_weather_ext",
        conn,
    )

print(f"Loaded {len(df)} stations across {df['region'].nunique()} regions")

fig = px.scatter_geo(
    df,
    lat="latitude", lon="longitude",
    color="region",
    color_discrete_map=region_colors,
    projection="mercator",
    width=1600, height=1000,
)

# Dots — slightly smaller, no outline
fig.update_traces(marker=dict(size=5, opacity=1.0, line=dict(width=0)))

# Dark theme with faint country outlines
fig.update_layout(
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    geo=dict(
        bgcolor="#0e1117",
        landcolor="#151a26",
        oceancolor="#0a0d14",
        showocean=True,
        showland=True,
        showcountries=True,
        countrycolor="#6b7899",
        countrywidth=0.6,
        showcoastlines=True,
        coastlinecolor="#6b7899",
        coastlinewidth=0.6,
        showframe=False,
        showrivers=False,
        showlakes=False,
        lataxis=dict(range=[34, 72]),
        lonaxis=dict(range=[-14, 42]),
    ),
    showlegend=False,
    margin=dict(l=0, r=0, t=0, b=0),
)

print("Rendering PNG...")
fig.write_image(str(OUT_PATH), scale=2)
print(f"Saved: {OUT_PATH}")
print(f"Size: {OUT_PATH.stat().st_size / 1024:.0f} KB")