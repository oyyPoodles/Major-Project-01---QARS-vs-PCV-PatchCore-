"""QARS vs PCV research dashboard. Launch from the project root:

    streamlit run dashboard/app.py

Read-only: it reads configs/, results/, checkpoints/ (existence only), docs/, src/ (docstrings)
and Dataset/ (via src.data.DatasetRegistry). It never writes project files, never launches or
stops experiments and never runs git.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import config  # noqa: E402
from dashboard.components import header, sidebar  # noqa: E402

st.set_page_config(page_title="QARS vs PCV · Research Dashboard", layout="wide",
                   page_icon=str(config.ASSETS_DIR / "logo.png"), initial_sidebar_state="auto")
header.load_css()
if (config.ASSETS_DIR / "wordmark.png").is_file():
    st.logo(str(config.ASSETS_DIR / "wordmark.png"), size="large", icon_image=str(config.ASSETS_DIR / "logo.png"))

P = Path(__file__).resolve().parent / "views"  # not "pages/": that name triggers Streamlit legacy auto-discovery
pages = {
    "Research": [
        st.Page(str(P / "01_Overview.py"), title="Overview", default=True),
        st.Page(str(P / "02_Datasets.py"), url_path="datasets", title="Datasets"),
        st.Page(str(P / "03_Model_Explorer.py"), url_path="model", title="Model Explorer"),
    ],
    "Experiments": [
        st.Page(str(P / "11_Experiment_Tracking.py"), url_path="tracking", title="Experiment Tracking"),
        st.Page(str(P / "04_Experiment_Analytics.py"), url_path="analytics", title="Experiment Analytics"),
        st.Page(str(P / "05_Category_Analysis.py"), url_path="category", title="Category Analysis"),
        st.Page(str(P / "06_Defect_Analysis.py"), url_path="defects", title="Defect Analysis"),
        st.Page(str(P / "10_Experiment_Comparison.py"), url_path="comparison", title="Method Comparison"),
    ],
    "Monitoring": [
        st.Page(str(P / "07_Resource_Monitor.py"), url_path="resources", title="Resource Monitor"),
    ],
    "Research modules": [
        st.Page(str(P / "08_QARS_Research.py"), url_path="qars", title="QARS"),
        st.Page(str(P / "09_PCV_Research.py"), url_path="pcv", title="PCV-PatchCore"),
    ],
}
nav = st.navigation(pages)
st.session_state["q_nav_section"] = next(                 # breadcrumb context for page headers
    (sec for sec, ps in pages.items() if any(p.url_path == nav.url_path for p in ps)), None)
sidebar.render()
nav.run()
