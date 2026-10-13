"""Render each regional radar chart separately, then combine into a 2x2 grid.

Reads app_data/radar_ratios.csv, writes reports/radar_fingerprints.png.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from PIL import Image

DATA = Path("app_data/radar_ratios.csv")
OUT = Path("reports/radar_fingerprints.png")
TMP = Path("reports/_radar_panels")
TMP.mkdir(parents=True, exist_ok=True)

PANELS = [
    ("Western Balkans",     "The Coal Signature",           "#d62728"),
    ("Southeastern Europe", "The Triple Threat",            "#e377c2"),
    ("Iberia",              "The Summer / Dust Signature",  "#d4a72c"),
    ("Western Europe",      "The Traffic Signature",        "#17becf"),
]

AXES = ["pm25", "pm10", "so2", "o3", "no2"]
AXIS_LABELS = ["PM2.5", "PM10", "SO2", "O3", "NO2"]

ratios = pd.read_csv(DATA, index_col="region")


def render_panel(region, subtitle, color, path):
    """Render a single radar chart to a PNG file."""
    values = [ratios.loc[region, ax] for ax in AXES]
    values_closed = values + [values[0]]
    theta_closed = AXIS_LABELS + [AXIS_LABELS[0]]

    fig = go.Figure()

    # Baseline ring (European average = 1.0)
    fig.add_trace(go.Scatterpolar(
        r=[1.0] * (len(AXES) + 1), theta=theta_closed,
        mode="lines",
        line=dict(color="rgba(200,200,200,0.35)", width=1, dash="dot"),
        showlegend=False, hoverinfo="skip",
    ))

    # Region shape
    fig.add_trace(go.Scatterpolar(
        r=values_closed, theta=theta_closed,
        mode="lines",
        fill="toself",
        fillcolor=color,
        opacity=0.40,
        line=dict(color=color, width=2.5),
        name=region,
        showlegend=False,
    ))

    fig.update_polars(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(
            visible=True, range=[0, 3.6],
            showticklabels=False,
            gridcolor="rgba(255,255,255,0.15)",
            linecolor="rgba(255,255,255,0.15)",
        ),
        angularaxis=dict(
            direction="counterclockwise",
            rotation=90,
            gridcolor="rgba(255,255,255,0.15)",
            linecolor="rgba(255,255,255,0.15)",
        ),
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{region}</b>  <span style='color:#aaaaaa'>— {subtitle}</span>",
            font=dict(size=20, color="#fafafa"),
            x=0.5, xanchor="center",
            y=0.97, yanchor="top",
        ),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
        width=700, height=700,
        margin=dict(l=40, r=40, t=90, b=40),
        showlegend=False,
    )

    fig.write_image(str(path), scale=2)
    print(f"Rendered {path}")


# --- Render each panel ----------------------------------------------------

panel_paths = []
for i, (region, subtitle, color) in enumerate(PANELS):
    p = TMP / f"panel_{i}.png"
    render_panel(region, subtitle, color, p)
    panel_paths.append(p)

# --- Combine into 2×2 grid ------------------------------------------------

imgs = [Image.open(p) for p in panel_paths]
w, h = imgs[0].size

grid = Image.new("RGB", (w * 2, h * 2), "#0e1117")
grid.paste(imgs[0], (0, 0))
grid.paste(imgs[1], (w, 0))
grid.paste(imgs[2], (0, h))
grid.paste(imgs[3], (w, h))

grid.save(OUT)
print(f"\nWrote combined image: {OUT}")
print(f"Size: {OUT.stat().st_size / 1024:.0f} KB")