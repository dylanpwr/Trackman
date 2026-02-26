"""
app.py — IronSight Dash Application
=====================================
Entry point for the web dashboard.  Handles video upload, orchestrates
analysis via ``analyzer.py`` and ``stats_engine.py``, and renders the
multi-tabbed analytical dashboard.

Threading strategy
------------------
Video analysis is CPU-intensive and can take 10–120 seconds depending on
video length and hardware.  A background ``threading.Thread`` runs the
analysis pipeline while a ``dcc.Interval`` component polls for progress
every 500 ms, keeping the Dash server responsive.

Video serving
-------------
Processed overlay frames are encoded to a base64 MP4 data URI by
``analyzer.encode_frames_to_base64_mp4`` and set as the ``src`` of an
``html.Video`` element.  For clips > ~30 s this can produce a large
payload; the function caps the longer edge at 720 px to keep it tractable.

Large upload handling
---------------------
``dcc.Upload`` base64-encodes the file in the browser before sending.
A 100 MB video becomes ~133 MB of JSON payload.  We configure:
  * ``dcc.Upload(max_size=500 * 1024 * 1024)``
  * ``server.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024``
For very long recordings users should trim to the relevant set (≤ 30 s).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import uuid
from typing import Any

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback_context, dcc, html
from dash.exceptions import PreventUpdate

from analyzer import LiftAnalyzer, encode_frames_to_base64_mp4
from stats_engine import (
    AnalyticsResult,
    PhaseDetectionError,
    run_full_analysis,
    PHASE_ECCENTRIC,
    PHASE_AMORTIZATION,
    PHASE_CONCENTRIC,
    PHASE_SETUP,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Global analysis state (shared between thread and callbacks)
# ---------------------------------------------------------------------------

_analysis_state: dict[str, Any] = {
    "status": "idle",       # idle | processing | done | error
    "progress": 0.0,        # 0.0–1.0
    "result": None,         # AnalyticsResult or None
    "video_b64": None,      # base64 data URI string or None
    "fps": None,            # float
    "frame_height": None,   # int
    "warnings": [],
    "error_msg": "",
}
_state_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Phase colours (consistent across all charts)
# ---------------------------------------------------------------------------

PHASE_COLORS = {
    PHASE_SETUP:         "rgba(80,  80,  80,  0.25)",
    PHASE_ECCENTRIC:     "rgba(59, 130, 246,  0.20)",   # blue
    PHASE_AMORTIZATION:  "rgba(156,163,175,  0.20)",    # grey
    PHASE_CONCENTRIC:    "rgba(34, 197, 94,  0.20)",    # green
}

PHASE_BORDER_COLORS = {
    PHASE_SETUP:         "rgba(80, 80, 80, 0.6)",
    PHASE_ECCENTRIC:     "rgba(59,130,246, 0.6)",
    PHASE_AMORTIZATION:  "rgba(156,163,175,0.6)",
    PHASE_CONCENTRIC:    "rgba(34,197, 94, 0.6)",
}

# ---------------------------------------------------------------------------
# Dash app initialisation
# ---------------------------------------------------------------------------

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="IronSight — Powerlifting Analytics",
    suppress_callback_exceptions=True,
)
server = app.server
server.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def _metric_card(card_id: str, label: str, default: str = "—") -> dbc.Card:
    return dbc.Card(
        dbc.CardBody([
            html.P(label, className="metric-label mb-1"),
            html.H3(default, id=card_id, className="metric-value mb-0"),
        ]),
        className="h-100 text-center",
    )


def _empty_figure(message: str = "Upload a video to begin analysis") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=14, color="#6b7280"),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig


def _chart_layout_defaults() -> dict:
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,13,13,1)",
        font=dict(color="#e0e0e0", family="Inter, sans-serif"),
        xaxis=dict(
            gridcolor="#2a2a2a",
            zerolinecolor="#444",
            tickfont=dict(color="#9ca3af"),
        ),
        yaxis=dict(
            gridcolor="#2a2a2a",
            zerolinecolor="#444",
            tickfont=dict(color="#9ca3af"),
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e0e0e0")),
        margin=dict(l=50, r=20, t=40, b=50),
        hovermode="x unified",
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

app.layout = dbc.Container(
    fluid=True,
    className="p-3",
    children=[

        # ── Header ────────────────────────────────────────────────────────
        dbc.Row(
            dbc.Col(
                html.Div([
                    html.H1("IronSight", className="d-inline-block mb-0 me-3",
                            style={"color": "#ef4444", "fontWeight": 800, "letterSpacing": "-1px"}),
                    html.Span("Powerlifting Analytics", className="text-muted fs-5 align-middle"),
                ]),
                className="mb-3 border-bottom pb-2",
            )
        ),

        # ── Main row ──────────────────────────────────────────────────────
        dbc.Row([

            # ── Left: Controls ─────────────────────────────────
            dbc.Col(width=3, children=[
                dbc.Card(dbc.CardBody([
                    html.H6("1. Upload Video", className="card-title text-uppercase text-muted mb-2"),
                    dcc.Upload(
                        id="upload-video",
                        children=html.Div([
                            html.I(className="bi bi-cloud-arrow-up me-2"),
                            "Drag & Drop or ",
                            html.A("Select Video", style={"color": "#ef4444"}),
                        ]),
                        max_size=500 * 1024 * 1024,
                        style={
                            "borderWidth": "2px",
                            "borderStyle": "dashed",
                            "borderRadius": "8px",
                            "borderColor": "#374151",
                            "textAlign": "center",
                            "padding": "20px",
                            "cursor": "pointer",
                            "color": "#9ca3af",
                        },
                    ),
                    html.Div(id="upload-filename", className="text-muted small mt-1"),
                    html.Hr(className="my-3"),

                    html.H6("2. Lift Type", className="card-title text-uppercase text-muted mb-2"),
                    dcc.Dropdown(
                        id="lift-type-dropdown",
                        options=[
                            {"label": "Squat",     "value": "squat"},
                            {"label": "Bench Press","value": "bench"},
                            {"label": "Deadlift",  "value": "deadlift"},
                        ],
                        value="squat",
                        clearable=False,
                        style={"backgroundColor": "#1a1a1a", "color": "#e0e0e0"},
                        className="mb-3",
                    ),

                    html.H6("3. Calibration", className="card-title text-uppercase text-muted mb-2"),
                    dbc.InputGroup([
                        dbc.Input(
                            id="plate-diameter-input",
                            type="number",
                            placeholder="Plate diameter (px)",
                            min=10,
                            step=1,
                            value=None,
                            style={"backgroundColor": "#1a1a1a", "color": "#e0e0e0",
                                   "borderColor": "#374151"},
                        ),
                        dbc.InputGroupText("px", style={"backgroundColor": "#1a1a1a",
                                                         "color": "#6b7280",
                                                         "borderColor": "#374151"}),
                    ], className="mb-1"),
                    html.Small(
                        "Measure the outer diameter of a 45 lb plate visible in the first frame.",
                        className="text-muted",
                    ),
                    html.Hr(className="my-3"),

                    dbc.Button(
                        "Analyze Lift",
                        id="analyze-button",
                        color="danger",
                        className="w-100 fw-bold",
                        disabled=True,
                        style={"letterSpacing": "0.05em"},
                    ),
                    dbc.Progress(
                        id="analysis-progress",
                        value=0,
                        className="mt-3",
                        style={"height": "6px"},
                        color="danger",
                        animated=True,
                        striped=True,
                    ),
                    html.Div(id="warnings-display", className="mt-2"),
                ])),
            ]),

            # ── Centre: Video + Metrics ─────────────────────────
            dbc.Col(width=5, children=[
                html.Video(
                    id="processed-video",
                    controls=True,
                    style={
                        "width": "100%",
                        "borderRadius": "8px",
                        "backgroundColor": "#111",
                        "minHeight": "300px",
                    },
                ),
                dbc.Row([
                    dbc.Col(_metric_card("metric-mpv",       "MPV (m/s)"),       width=3, className="mt-2"),
                    dbc.Col(_metric_card("metric-peak-vel",  "Peak Vel (m/s)"),  width=3, className="mt-2"),
                    dbc.Col(_metric_card("metric-lift-score","Lift Score"),       width=3, className="mt-2"),
                    dbc.Col(_metric_card("metric-symmetry",  "Symmetry"),         width=3, className="mt-2"),
                ], className="g-2"),
            ]),

            # ── Right: Analytics Tabs ───────────────────────────
            dbc.Col(width=4, children=[
                dbc.Tabs(
                    id="analytics-tabs",
                    active_tab="tab-velocity",
                    children=[
                        dbc.Tab(
                            dcc.Graph(id="chart-velocity", figure=_empty_figure(),
                                      style={"height": "420px"}, config={"displayModeBar": False}),
                            label="Velocity",
                            tab_id="tab-velocity",
                        ),
                        dbc.Tab(
                            dcc.Graph(id="chart-fv", figure=_empty_figure(),
                                      style={"height": "420px"}, config={"displayModeBar": False}),
                            label="F-V Profile",
                            tab_id="tab-fv",
                        ),
                        dbc.Tab(
                            dcc.Graph(id="chart-joints", figure=_empty_figure(),
                                      style={"height": "420px"}, config={"displayModeBar": False}),
                            label="Joint Angles",
                            tab_id="tab-joints",
                        ),
                        dbc.Tab(
                            dcc.Graph(id="chart-barpath", figure=_empty_figure(),
                                      style={"height": "420px"}, config={"displayModeBar": False}),
                            label="Bar Path",
                            tab_id="tab-barpath",
                        ),
                        dbc.Tab(
                            dcc.Graph(id="chart-phases", figure=_empty_figure(),
                                      style={"height": "420px"}, config={"displayModeBar": False}),
                            label="Phases",
                            tab_id="tab-phases",
                        ),
                    ],
                ),
            ]),
        ], className="g-3"),

        # ── Hidden stores and polling interval ────────────────────────────
        dcc.Store(id="store-analysis-status", data="idle"),
        dcc.Interval(id="progress-interval", interval=500, disabled=True),
    ],
)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

# ── Enable Analyze button once a file is uploaded and calibration entered ──

@app.callback(
    Output("analyze-button", "disabled"),
    Output("upload-filename", "children"),
    Input("upload-video", "filename"),
    Input("plate-diameter-input", "value"),
)
def toggle_analyze_button(filename, plate_px):
    if filename and plate_px and float(plate_px) > 0:
        return False, f"✓ {filename}"
    return True, filename or ""


# ── Trigger analysis in background thread ─────────────────────────────────

@app.callback(
    Output("store-analysis-status", "data"),
    Output("progress-interval", "disabled"),
    Input("analyze-button", "n_clicks"),
    State("upload-video", "contents"),
    State("upload-video", "filename"),
    State("lift-type-dropdown", "value"),
    State("plate-diameter-input", "value"),
    prevent_initial_call=True,
)
def trigger_analysis(n_clicks, video_contents, filename, lift_type, plate_diameter_px):
    if not video_contents or not plate_diameter_px:
        raise PreventUpdate

    with _state_lock:
        if _analysis_state["status"] == "processing":
            raise PreventUpdate
        _analysis_state["status"] = "processing"
        _analysis_state["progress"] = 0.0
        _analysis_state["result"] = None
        _analysis_state["video_b64"] = None
        _analysis_state["warnings"] = []
        _analysis_state["error_msg"] = ""

    # Decode and save video to disk
    content_type, content_string = video_contents.split(",", 1)
    video_bytes = base64.b64decode(content_string)
    ext = os.path.splitext(filename)[1] or ".mp4"
    video_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
    with open(video_path, "wb") as f:
        f.write(video_bytes)

    def _run():
        try:
            analyzer = LiftAnalyzer(
                lift_type=lift_type,
                plate_diameter_px=float(plate_diameter_px),
            )

            def _progress(p: float):
                with _state_lock:
                    _analysis_state["progress"] = p * 0.7  # reserve 30% for stats

            result = analyzer.process_video(video_path, progress_callback=_progress)

            analytics = run_full_analysis(
                kinematics_raw=result.kinematics,
                fps=result.fps,
                lift_type=lift_type,
                frame_height=result.frame_height,
                calibration_m_per_px=result.calibration_m_per_px,
            )

            with _state_lock:
                _analysis_state["progress"] = 0.9

            video_b64 = encode_frames_to_base64_mp4(result.overlay_frames, result.fps)

            with _state_lock:
                _analysis_state["status"] = "done"
                _analysis_state["progress"] = 1.0
                _analysis_state["result"] = analytics
                _analysis_state["video_b64"] = video_b64
                _analysis_state["fps"] = result.fps
                _analysis_state["frame_height"] = result.frame_height
                _analysis_state["warnings"] = result.warnings + analytics.warnings

        except Exception as exc:
            logger.exception("Analysis failed: %s", exc)
            with _state_lock:
                _analysis_state["status"] = "error"
                _analysis_state["error_msg"] = str(exc)
        finally:
            if os.path.exists(video_path):
                os.unlink(video_path)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return "processing", False  # enable interval polling


# ── Poll analysis progress ─────────────────────────────────────────────────

@app.callback(
    Output("analysis-progress", "value"),
    Output("analysis-progress", "label"),
    Output("store-analysis-status", "data", allow_duplicate=True),
    Output("progress-interval", "disabled", allow_duplicate=True),
    Input("progress-interval", "n_intervals"),
    prevent_initial_call=True,
)
def poll_progress(n_intervals):
    with _state_lock:
        status = _analysis_state["status"]
        progress = _analysis_state["progress"]

    pct = int(progress * 100)
    label = f"{pct}%" if pct > 0 else ""

    if status in ("done", "error", "idle"):
        return pct, label, status, True  # disable interval

    return pct, label, status, False


# ── Update video player ─────────────────────────────────────────────────────

@app.callback(
    Output("processed-video", "src"),
    Input("store-analysis-status", "data"),
    prevent_initial_call=True,
)
def update_video(status):
    if status != "done":
        raise PreventUpdate
    with _state_lock:
        video_b64 = _analysis_state.get("video_b64")
    if not video_b64:
        raise PreventUpdate
    return video_b64


# ── Update metric cards ─────────────────────────────────────────────────────

@app.callback(
    Output("metric-mpv",        "children"),
    Output("metric-peak-vel",   "children"),
    Output("metric-lift-score", "children"),
    Output("metric-symmetry",   "children"),
    Output("warnings-display",  "children"),
    Input("store-analysis-status", "data"),
    prevent_initial_call=True,
)
def update_metrics(status):
    if status == "error":
        with _state_lock:
            msg = _analysis_state.get("error_msg", "Unknown error")
        return "Err", "Err", "Err", "Err", dbc.Alert(f"Analysis failed: {msg}", color="danger")

    if status != "done":
        raise PreventUpdate

    with _state_lock:
        result: AnalyticsResult = _analysis_state.get("result")
        warnings = list(_analysis_state.get("warnings", []))

    if result is None:
        raise PreventUpdate

    warn_items = [dbc.Alert(w, color="warning", className="py-1 small") for w in warnings]

    return (
        f"{result.mpv:.3f}",
        f"{result.peak_velocity:.3f}",
        f"{result.lift_score:.0f}",
        f"{result.symmetry_score * 100:.0f}%",
        warn_items,
    )


# ── Update all charts ──────────────────────────────────────────────────────

@app.callback(
    Output("chart-velocity", "figure"),
    Output("chart-fv",       "figure"),
    Output("chart-joints",   "figure"),
    Output("chart-barpath",  "figure"),
    Output("chart-phases",   "figure"),
    Input("store-analysis-status", "data"),
    prevent_initial_call=True,
)
def update_charts(status):
    if status != "done":
        raise PreventUpdate

    with _state_lock:
        result: AnalyticsResult = _analysis_state.get("result")
        fps = _analysis_state.get("fps", 30.0)

    if result is None:
        raise PreventUpdate

    df = result.kinematics
    phases = result.phases

    return (
        _build_velocity_chart(df, phases, result),
        _build_fv_chart(result.force_velocity),
        _build_joints_chart(df, phases),
        _build_barpath_chart(df),
        _build_phases_chart(phases),
    )


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _add_phase_shapes(fig: go.Figure, phases: pd.DataFrame, df: pd.DataFrame) -> None:
    """Add coloured background rectangles for each movement phase."""
    if phases.empty or df.empty:
        return
    t = df["timestamp_s"]
    t_min, t_max = float(t.min()), float(t.max())

    for _, row in phases.iterrows():
        phase = row["phase"]
        # Map frame indices to timestamps
        s_rows = df[df["frame_idx"] >= row["start_frame"]]
        e_rows = df[df["frame_idx"] <= row["end_frame"]]
        x0 = float(s_rows["timestamp_s"].iloc[0]) if not s_rows.empty else t_min
        x1 = float(e_rows["timestamp_s"].iloc[-1]) if not e_rows.empty else t_max

        fig.add_vrect(
            x0=x0, x1=x1,
            fillcolor=PHASE_COLORS.get(phase, "rgba(80,80,80,0.15)"),
            line_color=PHASE_BORDER_COLORS.get(phase, "rgba(80,80,80,0.4)"),
            line_width=1,
            annotation_text=phase.capitalize(),
            annotation_position="top left",
            annotation_font=dict(size=9, color="#9ca3af"),
        )


def _build_velocity_chart(
    df: pd.DataFrame,
    phases: pd.DataFrame,
    result: AnalyticsResult,
) -> go.Figure:
    fig = go.Figure()

    t = df["timestamp_s"]
    vy = df["bar_vy_ms"]

    # Phase background
    _add_phase_shapes(fig, phases, df)

    # Zero line
    fig.add_hline(y=0, line_color="#374151", line_width=1, line_dash="dot")

    # Velocity trace
    fig.add_trace(go.Scatter(
        x=t, y=vy,
        mode="lines",
        name="Vertical Velocity",
        line=dict(color="#22c55e", width=2),
        hovertemplate="t=%{x:.2f}s<br>vy=%{y:.3f} m/s<extra></extra>",
    ))

    # Sticking point marker
    if result.sticking_point_frame >= 0:
        sp_rows = df[df["frame_idx"] == result.sticking_point_frame]
        if not sp_rows.empty:
            sp_t = float(sp_rows["timestamp_s"].iloc[0])
            fig.add_vline(
                x=sp_t,
                line_color="#ef4444",
                line_dash="dash",
                line_width=1.5,
                annotation_text=f"Sticking Point<br>{result.sticking_point_velocity:.3f} m/s",
                annotation_position="bottom right",
                annotation_font=dict(size=9, color="#ef4444"),
            )

    layout = _chart_layout_defaults()
    layout.update(dict(
        title=dict(text="Vertical Bar Velocity", font=dict(size=13, color="#e0e0e0")),
        xaxis_title="Time (s)",
        yaxis_title="Velocity (m/s)",
        showlegend=False,
    ))
    fig.update_layout(**layout)
    return fig


def _build_fv_chart(fv_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    if fv_df.empty:
        return _empty_figure("No F-V data (concentric phase not detected)")

    fig.add_trace(go.Scatter(
        x=fv_df["velocity_ms"],
        y=fv_df["relative_force_au"],
        mode="markers",
        name="F-V",
        marker=dict(
            color=fv_df.index,
            colorscale="RdYlGn",
            size=5,
            opacity=0.7,
            colorbar=dict(
                title="Time →",
                tickvals=[],
                thickness=10,
                len=0.5,
            ),
        ),
        hovertemplate="vel=%{x:.3f} m/s<br>F_rel=%{y:.3f} a.u.<extra></extra>",
    ))

    # Trendline
    if len(fv_df) >= 3:
        coeffs = np.polyfit(fv_df["velocity_ms"], fv_df["relative_force_au"], 1)
        v_range = np.linspace(fv_df["velocity_ms"].min(), fv_df["velocity_ms"].max(), 80)
        fig.add_trace(go.Scatter(
            x=v_range,
            y=np.polyval(coeffs, v_range),
            mode="lines",
            name="Trend",
            line=dict(color="#ef4444", width=1.5, dash="dash"),
        ))

    layout = _chart_layout_defaults()
    layout.update(dict(
        title=dict(text="Force-Velocity Profile (Relative, a.u.)", font=dict(size=13, color="#e0e0e0")),
        xaxis_title="Velocity (m/s)",
        yaxis_title="Relative Force (a.u.)",
        showlegend=False,
    ))
    fig.update_layout(**layout)
    return fig


def _build_joints_chart(df: pd.DataFrame, phases: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    _add_phase_shapes(fig, phases, df)

    t = df["timestamp_s"]
    joint_traces = [
        ("knee_angle_left",   "Knee L",   "#60a5fa"),
        ("knee_angle_right",  "Knee R",   "#3b82f6"),
        ("hip_angle_left",    "Hip L",    "#34d399"),
        ("hip_angle_right",   "Hip R",    "#10b981"),
        ("ankle_angle_left",  "Ankle L",  "#f59e0b"),
        ("ankle_angle_right", "Ankle R",  "#d97706"),
    ]
    for col, name, color in joint_traces:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=t, y=df[col],
                mode="lines",
                name=name,
                line=dict(color=color, width=1.5),
                hovertemplate=f"{name}: %{{y:.1f}}°<extra></extra>",
            ))

    layout = _chart_layout_defaults()
    layout.update(dict(
        title=dict(text="Joint Angles", font=dict(size=13, color="#e0e0e0")),
        xaxis_title="Time (s)",
        yaxis_title="Angle (°)",
        showlegend=True,
        hovermode="x unified",
    ))
    fig.update_layout(**layout)
    return fig


def _build_barpath_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    bar_x = df.get("bar_x_m_smooth", df.get("bar_x_m", pd.Series(dtype=float)))
    bar_y = df.get("bar_y_m_smooth", df.get("bar_y_m", pd.Series(dtype=float)))
    speed = df.get("bar_speed_ms", pd.Series(0.0, index=df.index))

    if bar_x.empty or bar_y.empty:
        return _empty_figure("No bar path data")

    # Reference vertical line at x = ref_x_m (mid-foot or mid-shoulder)
    ref_x = float(df["ref_x_m"].mean()) if "ref_x_m" in df.columns else float(bar_x.mean())
    fig.add_vline(
        x=ref_x,
        line_color="#374151",
        line_dash="dot",
        annotation_text="Reference",
        annotation_font=dict(size=9, color="#6b7280"),
    )

    # Coloured bar path
    fig.add_trace(go.Scatter(
        x=bar_x,
        y=bar_y,
        mode="lines+markers",
        name="Bar Path",
        marker=dict(
            color=speed,
            colorscale="RdYlGn",
            size=4,
            colorbar=dict(
                title="Speed (m/s)",
                thickness=10,
                len=0.5,
            ),
            cmin=0,
            cmax=1.5,
        ),
        line=dict(color="rgba(255,255,255,0.15)", width=1),
        hovertemplate="x=%{x:.3f} m<br>y=%{y:.3f} m<extra></extra>",
    ))

    # Start and end markers
    fig.add_trace(go.Scatter(
        x=[float(bar_x.iloc[0])],
        y=[float(bar_y.iloc[0])],
        mode="markers",
        marker=dict(color="#22c55e", size=10, symbol="circle"),
        name="Start",
        showlegend=True,
    ))
    fig.add_trace(go.Scatter(
        x=[float(bar_x.iloc[-1])],
        y=[float(bar_y.iloc[-1])],
        mode="markers",
        marker=dict(color="#ef4444", size=10, symbol="square"),
        name="End",
        showlegend=True,
    ))

    layout = _chart_layout_defaults()
    layout.update(dict(
        title=dict(text="Bar Path (Horizontal vs Vertical)", font=dict(size=13, color="#e0e0e0")),
        xaxis_title="Horizontal Position (m)",
        yaxis_title="Height (m)",
        showlegend=True,
        hovermode="closest",
    ))
    fig.update_layout(**layout)
    return fig


def _build_phases_chart(phases: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    if phases.empty:
        return _empty_figure("Phase data not available")

    phase_order = [PHASE_SETUP, PHASE_ECCENTRIC, PHASE_AMORTIZATION, PHASE_CONCENTRIC]

    for i, (_, row) in enumerate(phases.iterrows()):
        phase = row["phase"]
        color = PHASE_COLORS.get(phase, "rgba(80,80,80,0.4)").replace("0.20", "0.8").replace("0.25", "0.8")
        fig.add_trace(go.Bar(
            x=[row["duration_s"]],
            y=[phase.capitalize()],
            orientation="h",
            name=phase.capitalize(),
            marker=dict(color=color),
            text=f"{row['duration_s']:.2f}s",
            textposition="inside",
            hovertemplate=(
                f"Phase: {phase}<br>"
                f"Start: {row['start_frame']} fr<br>"
                f"End: {row['end_frame']} fr<br>"
                f"Duration: {row['duration_s']:.3f}s<extra></extra>"
            ),
        ))

    layout = _chart_layout_defaults()
    layout.update(dict(
        title=dict(text="Phase Segmentation", font=dict(size=13, color="#e0e0e0")),
        xaxis_title="Duration (s)",
        yaxis_title="",
        barmode="stack",
        showlegend=False,
        hovermode="y",
    ))
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
