"""Plotly chart builders with one consistent monochrome scientific template.

Rules: white plot area, thin gray grid, black primary series; at most three series per chart, told apart by
lightness *and* marker shape / line dash (never colour alone); no dual axes; metrics near 1.0 use horizontal
lollipop charts (value axis zoomed and stated in the caption), magnitudes use zero-based bars; every mark
carries a numeric hover tooltip; tables are offered beside charts.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from dashboard.components import theme as T

FONT = T.FONT
SYMBOLS = ["circle", "square", "diamond"]
DASHES = ["solid", "dash", "dot"]

_axis = dict(gridcolor=T.GRID, gridwidth=1, linecolor=T.AXIS, linewidth=1, showline=True, zeroline=False,
             ticks="outside", tickcolor=T.AXIS, ticklen=4, tickfont=dict(size=11, color=T.TEXT_2),
             title=dict(font=dict(size=12, color=T.TEXT_2), standoff=8), automargin=True)
pio.templates["qars_mono"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor=T.SURFACE, plot_bgcolor=T.SURFACE,
    font=dict(family=FONT, color=T.TEXT_2, size=12),
    title=dict(font=dict(color=T.TEXT, size=14, family=FONT, weight=600), x=0.01, xanchor="left", y=0.98,
               yanchor="top", pad=dict(t=4, b=8)),
    xaxis=_axis, yaxis=_axis,
    colorway=T.SERIES,
    hoverlabel=dict(bgcolor=T.SURFACE, bordercolor=T.DARK, font=dict(family=FONT, color=T.TEXT, size=12)),
    legend=dict(font=dict(color=T.TEXT_2, size=11), bgcolor="rgba(0,0,0,0)", orientation="h", y=1.01, yanchor="bottom",
                x=0, xanchor="left"),
    margin=dict(l=10, r=40, t=58, b=10),
    barcornerradius=1,
))
TEMPLATE = "qars_mono"
PLOT_CONFIG = {"displaylogo": False, "displayModeBar": False}   # hover tooltips stay; no toolbar over titles


def _colors(cats: Sequence[str], highlight: Optional[Iterable[str]]) -> list[str]:
    hl = set(highlight or [])
    if not hl:
        return [T.DARK] * len(cats)
    return [T.DARK if c in hl else T.MUTED_MARK for c in cats]


def dot_plot(df: pd.DataFrame, metric: str, label: str, highlight=None, fmt: str = ".4f",
             low_flag: Optional[str] = None, y: str = "category", height: Optional[int] = None) -> go.Figure:
    """Horizontal Cleveland dot plot (value axis not forced to zero)."""
    d = df[[y, metric] + ([low_flag] if low_flag else [])].dropna(subset=[metric]).sort_values(metric)
    cats = d[y].astype(str).tolist()
    symbols = ["circle-open" if (low_flag and bool(v)) else "circle" for v in (d[low_flag] if low_flag else [0] * len(d))]
    fig = go.Figure(go.Scatter(
        x=d[metric], y=cats, mode="markers",
        marker=dict(size=10, color=_colors(cats, highlight), symbol=symbols,
                    line=dict(width=1.6, color=_colors(cats, highlight))),
        hovertemplate=f"<b>%{{y}}</b><br>{label}: %{{x:{fmt}}}<extra></extra>"))
    lo, hi = float(d[metric].min()) if len(d) else 0, float(d[metric].max()) if len(d) else 1
    pad = max((hi - lo) * 0.15, 0.002)
    for c, v in zip(cats, d[metric]):      # lollipop stems from the axis start help reading across rows
        fig.add_shape(type="line", x0=lo - pad, x1=v, y0=c, y1=c, line=dict(color="#C9C9C9", width=1.5),
                      layer="below")
    fig.update_layout(template=TEMPLATE, title=label, height=height or max(220, 34 * len(cats) + 70),
                      xaxis=dict(range=[lo - pad, min(hi + pad, 1.0005) if hi <= 1 else hi + pad], nticks=5),
                      margin=dict(t=48),
                      yaxis=dict(showgrid=False, ticks=""), showlegend=False)
    return fig


def bar_chart(df: pd.DataFrame, metric: str, label: str, highlight=None, fmt: str = ",.1f",
              horizontal: bool = True, note: Optional[dict] = None) -> go.Figure:
    """Zero-based bar chart for magnitudes. `note` maps category -> annotation text."""
    d = df[["category", metric]].dropna().sort_values(metric)
    cats = d["category"].astype(str).tolist()
    text = [note.get(c, "") if note else "" for c in cats]
    if horizontal:
        tr = go.Bar(x=d[metric], y=cats, orientation="h", marker_color=_colors(cats, highlight),
                    customdata=text, hovertemplate=f"<b>%{{y}}</b><br>{label}: %{{x:{fmt}}}%{{customdata}}<extra></extra>")
    else:
        tr = go.Bar(x=cats, y=d[metric], marker_color=_colors(cats, highlight), customdata=text,
                    hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:{fmt}}}%{{customdata}}<extra></extra>")
    fig = go.Figure(tr)
    fig.update_layout(template=TEMPLATE, title=label, bargap=0.45, showlegend=False,
                      height=max(240, 32 * len(cats) + 80) if horizontal else 360)
    if horizontal:
        fig.update_yaxes(showgrid=False, ticks="")
        fig.update_xaxes(rangemode="tozero")
    else:
        fig.update_xaxes(showgrid=False, ticks="")
        fig.update_yaxes(rangemode="tozero")
    return fig


def stacked_bar(df: pd.DataFrame, parts: dict[str, str], title: str, fmt: str = ",.0f") -> go.Figure:
    """Horizontal stacked bar of components (e.g. feature extraction + coreset = fit)."""
    d = df.dropna(subset=list(parts)).copy()
    d["_total"] = d[list(parts)].sum(axis=1)
    d = d.sort_values("_total")
    fig = go.Figure()
    for i, (col, name) in enumerate(parts.items()):
        fig.add_bar(x=d[col], y=d["category"], orientation="h", name=name,
                    marker=dict(color=T.SERIES[i % len(T.SERIES)], line=dict(color=T.SURFACE, width=1.5)),
                    hovertemplate=f"<b>%{{y}}</b><br>{name}: %{{x:{fmt}}} s<extra></extra>")
    fig.update_layout(template=TEMPLATE, title=title, barmode="stack", bargap=0.45,
                      height=max(260, 32 * len(d) + 90))
    fig.update_yaxes(showgrid=False, ticks="")
    return fig


def _luminance(hex_color: str) -> float:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def heatmap(frame: pd.DataFrame, title: str, fmt: str = ".4f") -> go.Figure:
    """Category x metric heatmap, single-hue sequential ramp; cell text ink chosen per cell for contrast."""
    import numpy as np

    z = frame.values.astype(float)
    ramp = T.SEQ_GRAY
    scale = [[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)]
    lo, hi = np.nanmin(z), np.nanmax(z)
    fig = go.Figure(go.Heatmap(
        z=z, x=list(frame.columns), y=list(frame.index), colorscale=scale, zmin=lo, zmax=hi, xgap=3, ygap=3,
        hovertemplate="<b>%{y}</b> · %{x}: %{z:" + fmt + "}<extra></extra>",
        colorbar=dict(outlinewidth=0, tickfont=dict(color=T.TEXT_2), thickness=12)))
    for i, cat in enumerate(frame.index):
        for j, col in enumerate(frame.columns):
            v = z[i, j]
            if np.isnan(v):
                continue
            k = int(round((v - lo) / (hi - lo) * (len(ramp) - 1))) if hi > lo else len(ramp) - 1
            ink = T.TEXT if _luminance(ramp[k]) > 0.25 else "#FFFFFF"
            fig.add_annotation(x=col, y=cat, text=format(v, fmt), showarrow=False, font=dict(color=ink, size=11))
    fig.update_layout(template=TEMPLATE, title=title, height=max(260, 34 * len(frame) + 110),
                      margin=dict(l=10, r=20, t=50, b=40))
    fig.update_xaxes(showgrid=False, side="bottom", showline=False, ticks="")
    fig.update_yaxes(showgrid=False, autorange="reversed", showline=False, ticks="")
    return fig


def scatter(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str, title: str,
            xfmt: str = ",.1f", yfmt: str = ".4f") -> go.Figure:
    d = df[["category", x, y]].dropna()
    fig = go.Figure(go.Scatter(
        x=d[x], y=d[y], mode="markers+text", text=d["category"], textposition="top center",
        textfont=dict(color=T.TEXT_2, size=11),
        marker=dict(size=10, color=T.DARK, line=dict(color=T.SURFACE, width=1.5)),
        hovertemplate=f"<b>%{{text}}</b><br>{xlabel}: %{{x:{xfmt}}}<br>{ylabel}: %{{y:{yfmt}}}<extra></extra>"))
    fig.update_layout(template=TEMPLATE, title=title, height=420, xaxis_title=xlabel, yaxis_title=ylabel,
                      showlegend=False)
    return fig


def grouped_dots(df: pd.DataFrame, y: str, x: str, group: str, order: Sequence[str], title: str,
                 xlabel: str, extra_hover: Optional[str] = None, low_flag: Optional[str] = None) -> go.Figure:
    """Dots for up to 3 groups (validated all-pairs slots); low-support points are hollow."""
    fig = go.Figure()
    for i, g in enumerate(order[:3]):
        d = df[df[group] == g]
        if d.empty:
            continue
        sym = ["circle-open" if (low_flag and bool(v)) else "circle" for v in (d[low_flag] if low_flag else [0] * len(d))]
        cd = d[extra_hover] if extra_hover else None
        fig.add_scatter(x=d[x], y=d[y], mode="markers", name=str(g), customdata=cd,
                        marker=dict(size=10, color=T.SERIES[i], symbol=[f"{SYMBOLS[i]}-open" if x.endswith("open") else SYMBOLS[i] for x in sym],
                                    line=dict(width=1.6, color=T.SERIES[i] if i else T.DARK)),
                        hovertemplate=(f"<b>%{{y}}</b> · {g}<br>{xlabel}: %{{x:.4f}}"
                                       + ("<br>regions: %{customdata}" if extra_hover else "") + "<extra></extra>"))
    fig.update_layout(template=TEMPLATE, title=title, height=max(260, 34 * df[y].nunique() + 100),
                      xaxis_title=xlabel)
    fig.update_yaxes(showgrid=False, ticks="", categoryorder="category descending")
    return fig


def line_history(df: pd.DataFrame, x: str, ys: dict[str, str], title: str, yaxis_title: str,
                 x_title: str = "", gaps: Sequence[tuple] = (), height: int = 300,
                 hline: Optional[tuple[float, str]] = None) -> go.Figure:
    """One measure family per chart (no dual axes). `gaps` = [(t0, t1, dur)] shaded as no-data."""
    fig = go.Figure()
    for i, (col, name) in enumerate(ys.items()):
        if col in df:
            fig.add_scatter(x=df[x], y=df[col], mode="lines", name=name, line=dict(width=1.8, color=T.SERIES[i % 3], dash=DASHES[i % 3]),
                            connectgaps=False, hovertemplate=f"{name}: %{{y:,.0f}}<extra></extra>")
    for g in gaps:
        fig.add_vrect(x0=g[0], x1=g[1], fillcolor=T.TEXT_3, opacity=0.14, line_width=0,
                      annotation_text="no samples", annotation_position="top left",
                      annotation_font=dict(color=T.TEXT_2, size=10))
    if hline:
        fig.add_hline(y=hline[0], line=dict(color=T.BAD, width=1, dash="dot"),
                      annotation_text=hline[1], annotation_font=dict(color=T.TEXT_2, size=10))
    fig.update_layout(template=TEMPLATE, title=title, height=height, yaxis_title=yaxis_title,
                      xaxis_title=x_title, hovermode="x unified", showlegend=len(ys) > 1)
    return fig


def histogram_by_label(per_image: pd.DataFrame, title: str, threshold: Optional[float] = None,
                       threshold_label: str = "") -> go.Figure:
    fig = go.Figure()
    for color, (lab, name) in zip((T.SERIES[1], T.DARK), ((0, "normal"), (1, "defective"))):
        d = per_image[per_image["label"] == lab]
        if len(d):
            fig.add_histogram(x=d["score"], name=f"{name} (n={len(d)})", opacity=0.8, nbinsx=30, bingroup=1,
                              marker=dict(color=color, line=dict(color=T.SURFACE, width=1)),
                              hovertemplate=f"{name}<br>score %{{x}}<br>count %{{y}}<extra></extra>")
    if threshold is not None:
        fig.add_vline(x=threshold, line=dict(color=T.BAD, dash="dot", width=1),
                      annotation_text=threshold_label, annotation_font=dict(color=T.TEXT_2, size=10))
    fig.update_layout(template=TEMPLATE, title=title, barmode="overlay", height=320,
                      xaxis_title="image anomaly score", yaxis_title="images")
    return fig


def box_by_group(per_image: pd.DataFrame, group: str, title: str) -> go.Figure:
    fig = go.Figure()
    for g, d in sorted(per_image.groupby(group), key=lambda kv: str(kv[0])):
        is_normal = str(g) in ("good", "regular") and (d["label"] == 0).all()
        fig.add_box(y=d["score"], name=f"{g}<br>n={len(d)}", boxpoints="all", jitter=0.4, pointpos=0,
                    marker=dict(size=5, color=T.SERIES[1] if is_normal else T.DARK, opacity=0.8),
                    line=dict(color=T.SERIES[1] if is_normal else T.DARK, width=1.5),
                    fillcolor="rgba(0,0,0,0)", customdata=d.get("filename"),
                    hovertemplate="%{customdata}<br>score %{y:.3f}<extra></extra>")
    fig.update_layout(template=TEMPLATE, title=title, height=400, showlegend=False,
                      yaxis_title="image anomaly score")
    fig.update_xaxes(showgrid=False, tickangle=0, automargin=True)
    return fig


def grouped_bar(df: pd.DataFrame, y: str, x: str, group: str, order: Sequence[str], title: str, xlabel: str,
                extra_hover: Optional[str] = None, low_flag: Optional[str] = None, fmt: str = ".4f",
                x_range: Optional[tuple] = None) -> go.Figure:
    """Horizontal grouped bars for up to 3 groups (black / gray / light gray). Low-support bars are hatched."""
    fig = go.Figure()
    for i, g in reversed(list(enumerate(order[:3]))):    # first group drawn on top within each category
        d = df[df[group] == g]
        if d.empty:
            continue
        hatch = ["/" if (low_flag and bool(v)) else "" for v in (d[low_flag] if low_flag else [0] * len(d))]
        fig.add_bar(x=d[x], y=d[y], orientation="h", name=str(g), customdata=d[extra_hover] if extra_hover else None,
                    marker=dict(color=T.SERIES[i], line=dict(color=T.DARK if i == 2 else T.SURFACE, width=1),
                                pattern=dict(shape=hatch, fgcolor=T.SURFACE if i == 0 else T.DARK, size=5,
                                             fillmode="overlay")),
                    hovertemplate=(f"<b>%{{y}}</b> · {g}<br>{xlabel}: %{{x:{fmt}}}"
                                   + ("<br>regions: %{customdata}" if extra_hover else "") + "<extra></extra>"))
    fig.update_layout(template=TEMPLATE, title=title, barmode="group", bargap=0.3, bargroupgap=0.08,
                      height=max(300, 60 * df[y].nunique() + 110), xaxis_title=xlabel,
                      legend=dict(traceorder="reversed"))
    fig.update_yaxes(showgrid=False, ticks="", categoryorder="category descending")
    if x_range:
        fig.update_xaxes(range=list(x_range))
    return fig
