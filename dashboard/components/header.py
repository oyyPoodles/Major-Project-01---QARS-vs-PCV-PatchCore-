"""Page header and section titles."""

from __future__ import annotations

from html import escape

import streamlit as st

from dashboard import config


def load_css() -> None:
    try:
        css = config.CSS_FILE.read_text(encoding="utf-8")
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", kicker: str = config.PROJECT_NAME) -> None:
    sub = f"<div class='q-sub'>{escape(subtitle)}</div>" if subtitle else ""
    st.markdown(f"<div class='q-header'><div class='q-kicker'>{escape(kicker)}</div>"
                f"<h1 class='q-title'>{escape(title)}</h1>{sub}</div>", unsafe_allow_html=True)


def section(title: str, caption: str = "") -> None:
    cap = f"<div class='q-section-cap'>{escape(caption)}</div>" if caption else ""
    st.markdown(f"<div class='q-section'><h3>{escape(title)}</h3>{cap}</div>", unsafe_allow_html=True)
