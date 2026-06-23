"""Live dashboard for the fascia shear-wave wearable.

Run:  python -m app.dashboard   (then open http://127.0.0.1:8050)

Pick a tissue and exciter frequency; the app simulates the wavefield, digitizes
it through the modelled sensor chain and shows the propagating shear wave, the
array traces, and the live stiffness / fascia-state readout.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html
from dash.dependencies import Input, Output

from fascia.config import HardwareConfig
from fascia.detect import analyze
from fascia.physics import TISSUES, simulate
from fascia.sensors import digitize

CLASS_COLORS = {
    "fat / non-fascia": "#6c757d",
    "muscle or soft fascia": "#0d6efd",
    "healthy fascia": "#198754",
    "stiff / restricted fascia": "#dc3545",
}

app = Dash(__name__, title="Fascia SWE Wearable")
server = app.server


def _controls() -> html.Div:
    return html.Div(
        style={"display": "flex", "gap": "24px", "alignItems": "center", "flexWrap": "wrap"},
        children=[
            html.Div(
                [
                    html.Label("Tissue under array", style={"fontWeight": "bold"}),
                    dcc.Dropdown(
                        id="tissue",
                        options=[{"label": t.name, "value": k} for k, t in TISSUES.items()],
                        value="healthy_fascia",
                        clearable=False,
                        style={"width": "260px"},
                    ),
                ]
            ),
            html.Div(
                [
                    html.Label("Exciter frequency (Hz)", style={"fontWeight": "bold"}),
                    dcc.Slider(
                        id="frequency",
                        min=80,
                        max=400,
                        step=20,
                        value=200,
                        marks={f: str(f) for f in range(100, 401, 100)},
                    ),
                ],
                style={"width": "360px"},
            ),
        ],
    )


app.layout = html.Div(
    style={"fontFamily": "system-ui, sans-serif", "maxWidth": "1100px", "margin": "24px auto"},
    children=[
        html.H2("Fascia-Detecting Wearable — Shear-Wave Elastography"),
        html.P(
            "ESP32-S3 · ADS131M0x (24-bit simultaneous) · ADXL355 array · LRA exciter. "
            "Shear-wave speed → tissue stiffness (E = 3ρc²)."
        ),
        _controls(),
        html.Div(id="readout", style={"margin": "20px 0"}),
        dcc.Graph(id="wavefield"),
        dcc.Graph(id="traces"),
    ],
)


def _readout_card(result) -> html.Div:
    color = CLASS_COLORS.get(result.classification, "#343a40")
    return html.Div(
        style={
            "display": "flex",
            "gap": "16px",
            "flexWrap": "wrap",
        },
        children=[
            _stat("Classification", result.classification, color),
            _stat("Shear speed", f"{result.speed_ms:.2f} m/s", "#343a40"),
            _stat("Stiffness (E)", f"{result.stiffness_kpa:.0f} kPa", "#343a40"),
            _stat("Confidence", f"{result.confidence:.0%}", "#343a40"),
        ],
    )


def _stat(label: str, value: str, color: str) -> html.Div:
    return html.Div(
        style={
            "padding": "14px 18px",
            "borderRadius": "10px",
            "background": "#f8f9fa",
            "borderLeft": f"6px solid {color}",
            "minWidth": "180px",
        },
        children=[
            html.Div(label, style={"fontSize": "12px", "color": "#6c757d"}),
            html.Div(value, style={"fontSize": "20px", "fontWeight": "bold", "color": color}),
        ],
    )


@app.callback(
    Output("readout", "children"),
    Output("wavefield", "figure"),
    Output("traces", "figure"),
    Input("tissue", "value"),
    Input("frequency", "value"),
)
def update(tissue_key: str, frequency: float):
    tissue = TISSUES[tissue_key]
    hw = HardwareConfig()
    hw = replace(hw, exciter=replace(hw.exciter, frequency_hz=float(frequency)))

    travel = hw.aperture_m / tissue.shear_speed_ms
    duration = travel * 2.5 + hw.exciter.n_cycles / float(frequency)
    field = simulate(
        tissue,
        frequency_hz=float(frequency),
        n_cycles=hw.exciter.n_cycles,
        length_m=hw.aperture_m * 1.5,
        duration_s=duration,
        source_amplitude_m=hw.exciter.amplitude_m,
    )
    data = digitize(field, hw, rng=np.random.default_rng(0))
    result = analyze(data, float(frequency), density_kg_m3=tissue.density_kg_m3)

    # Heatmap of displacement (x vs time) — the propagating shear wave.
    disp = field.displacement
    wf = go.Figure(
        go.Heatmap(
            z=disp.T,
            x=field.t * 1e3,
            y=field.x * 1e3,
            colorscale="RdBu",
            zmid=0,
            colorbar={"title": "u"},
        )
    )
    for p in data.positions_m:
        wf.add_hline(y=p * 1e3, line={"color": "rgba(0,0,0,0.25)", "width": 1})
    wf.update_layout(
        title="Shear-wave field (sensor depths dashed)",
        xaxis_title="time (ms)",
        yaxis_title="position along array (mm)",
        height=380,
        margin={"l": 60, "r": 20, "t": 50, "b": 40},
    )

    # Digitized array traces, offset vertically per sensor.
    tr = go.Figure()
    span = np.max(np.abs(data.traces)) + 1e-9
    for j in range(data.traces.shape[1]):
        tr.add_trace(
            go.Scatter(
                x=data.t * 1e3,
                y=data.traces[:, j] / span + j,
                mode="lines",
                name=f"{data.positions_m[j] * 1e3:.0f} mm",
            )
        )
    tr.update_layout(
        title="Digitized accelerometer traces (offset per sensor)",
        xaxis_title="time (ms)",
        yaxis_title="sensor (stacked)",
        height=360,
        margin={"l": 60, "r": 20, "t": 50, "b": 40},
    )

    return _readout_card(result), wf, tr


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
