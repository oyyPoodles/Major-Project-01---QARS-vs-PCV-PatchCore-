"""KPI cards. Missing values render as an em dash with a reason, never as zero."""

from __future__ import annotations

from html import escape
from typing import Optional, Sequence

import streamlit as st


def fmt_value(v, fmt: str = "{:.4f}", missing: str = "—") -> str:
    if v is None:
        return missing
    try:
        if v != v:          # NaN
            return missing
    except TypeError:
        pass
    try:
        return fmt.format(v)
    except (ValueError, TypeError):
        return str(v)


def fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds != seconds:
        return "—"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else (f"{m}m {sec:02d}s" if m else f"{sec}s")


def card_html(label: str, value: str, sub: str = "", accent: bool = False) -> str:
    """accent=True marks a headline metric (black top rule). Long identifiers (hashes) use a smaller mono face."""
    cls = "q-card q-card-accent" if accent else "q-card"
    vcls = "q-card-value small" if (len(value) > 12 and " " not in value) else "q-card-value"
    sub_html = f"<div class='q-card-sub'>{escape(sub)}</div>" if sub else ""
    return (f"<div class='{cls}'><div class='q-card-label'>{escape(label)}</div>"
            f"<div class='{vcls}'>{escape(value)}</div>{sub_html}</div>")


def cards(items: Sequence[tuple], columns: Optional[int] = None) -> None:
    """items: (label, value_str, sub_str[, accent])."""
    cols = st.columns(columns or len(items))
    for i, it in enumerate(items):
        label, value, sub = it[0], it[1], (it[2] if len(it) > 2 else "")
        accent = it[3] if len(it) > 3 else False
        with cols[i % len(cols)]:
            st.markdown(card_html(label, value, sub, accent), unsafe_allow_html=True)
