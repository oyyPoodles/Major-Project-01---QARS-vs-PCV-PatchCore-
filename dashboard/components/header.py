"""Page header (breadcrumb, title, subtitle, last-updated stamp, refresh) and section titles."""

from __future__ import annotations

from html import escape
from typing import Optional

import streamlit as st

from dashboard import config, state


def load_css() -> None:
    try:
        css = config.CSS_FILE.read_text(encoding="utf-8")
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", kicker: Optional[str] = None, tag: Optional[str] = None,
                refresh: bool = True) -> None:
    """kicker overrides the breadcrumb section (default: the navigation group set by app.py).
    tag renders a bordered label next to the title, e.g. 'Proposed'."""
    section = kicker or st.session_state.get("q_nav_section") or config.PROJECT_NAME
    crumb = f"{escape(config.PROJECT_NAME)} &nbsp;/&nbsp; <b>{escape(section)}</b>"
    tag_html = f"<span class='q-tag dashed'>{escape(tag)}</span>" if tag else ""
    sub = f"<div class='q-sub'>{escape(subtitle)}</div>" if subtitle else ""
    left, right = st.columns([5, 1], vertical_alignment="top")
    with left:
        st.markdown(f"<div class='q-crumb'>{crumb}</div><h1 class='q-title'>{escape(title)}{tag_html}</h1>{sub}",
                    unsafe_allow_html=True)
    with right:
        if "q_last_refresh" not in st.session_state:
            state.mark_refreshed()
        st.markdown(f"<div class='q-meta'>Last updated<br><b>{escape(state.last_refresh())}</b></div>",
                    unsafe_allow_html=True)
        if refresh and st.button("Refresh", key=f"hdr_refresh_{title}", width="stretch",
                                 help="Re-read result files now (clears the dashboard cache)."):
            st.cache_data.clear()
            state.mark_refreshed()
            st.rerun()
    st.markdown("<div class='q-header'></div>", unsafe_allow_html=True)


def section(title: str, caption: str = "") -> None:
    cap = f"<div class='q-section-cap'>{escape(caption)}</div>" if caption else ""
    st.markdown(f"<div class='q-section'><h3>{escape(title)}</h3>{cap}</div>", unsafe_allow_html=True)


def kv(rows: dict, raw_keys: tuple = ()) -> None:
    """Key/value panel; values are escaped unless their key is listed in raw_keys (trusted HTML)."""
    st.markdown("<div class='q-kv'>" + "".join(
        f"<div class='k'>{escape(str(k))}</div><div class='v'>"
        f"{v if k in raw_keys else escape('—' if v is None else str(v))}</div>" for k, v in rows.items()) + "</div>",
        unsafe_allow_html=True)
