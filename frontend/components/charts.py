"""
Agri Nexa AI — Interactive Plotly Chart Generators
==================================================
"""

from typing import Any, Dict, List

import plotly.graph_objects as go


def plot_probability_bars(
    candidates: List[Dict[str, Any]],
    label_key: str,
    prob_key: str,
    title: str,
) -> go.Figure:
    """Render horizontal probability breakdown chart."""
    labels = [str(c[label_key]) for c in reversed(candidates)]
    probs = [float(c[prob_key]) for c in reversed(candidates)]
    colors = ["#7D9B79"] * (len(labels) - 1) + ["#173D2B"]

    fig = go.Figure(
        go.Bar(
            x=probs,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{p:.1f}%" for p in probs],
            textposition="auto",
            textfont=dict(color="white", size=12, family="Inter"),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#173D2B", family="Inter")),
        xaxis=dict(title="Confidence (%)", range=[0, 108], showgrid=True, gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(title="", tickfont=dict(size=12, color="#202722")),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=45, b=25),
        height=270,
    )
    return fig


def plot_vitality_gauge(vitality_score: float, status_label: str) -> go.Figure:
    """Render Crop Vitality Score gauge (0–100)."""
    color = "#2E7D32" if status_label == "Healthy" else ("#F57C00" if "Moderate" in status_label else "#C62828")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=vitality_score,
            number={"suffix": "%", "font": {"size": 34, "color": "#173D2B", "family": "Inter"}},
            title={"text": f"Crop Vitality Index ({status_label})", "font": {"size": 15, "color": "#202722"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "bgcolor": "#F0F2ED",
                "steps": [
                    {"range": [0, 40], "color": "rgba(198, 40, 40, 0.14)"},
                    {"range": [40, 75], "color": "rgba(245, 124, 0, 0.14)"},
                    {"range": [75, 100], "color": "rgba(46, 125, 50, 0.16)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=55, b=15),
        height=270,
    )
    return fig


def plot_health_radar(radar_comparison: Dict[str, Dict[str, Any]]) -> go.Figure:
    """Plot user crop & soil parameters relative to 100% Healthy Reference Mean."""
    metrics = list(radar_comparison.keys())
    user_pcts = [min(float(radar_comparison[m]["percent_of_healthy"]), 160.0) for m in metrics]
    baseline_pcts = [100.0 for _ in metrics]

    metrics_closed = metrics + [metrics[0]]
    user_closed = user_pcts + [user_pcts[0]]
    base_closed = baseline_pcts + [baseline_pcts[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=base_closed,
            theta=metrics_closed,
            fill="toself",
            fillcolor="rgba(125, 155, 121, 0.16)",
            line=dict(color="#7D9B79", dash="dash", width=2),
            name="Healthy Baseline (100%)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=user_closed,
            theta=metrics_closed,
            fill="toself",
            fillcolor="rgba(23, 61, 43, 0.24)",
            line=dict(color="#173D2B", width=3),
            name="Measured Plot Profile (%)",
        )
    )
    fig.update_layout(
        title=dict(text="Plot Readings vs. Healthy Reference (%)", font=dict(size=15, color="#173D2B")),
        polar=dict(radialaxis=dict(visible=True, range=[0, 160], ticksuffix="%")),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=45, r=45, t=55, b=55),
        height=350,
    )
    return fig
