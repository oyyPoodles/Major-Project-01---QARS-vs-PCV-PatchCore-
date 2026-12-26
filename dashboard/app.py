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
                   page_icon=str(config.ASSETS_DIR / "logo.png"), initial_sidebar_state="expanded")
header.load_css()

P = Path(__file__).resolve().parent / "views"  # not "pages/": that name triggers Streamlit legacy auto-discovery
pages = {
    "Research": [
        st.Page(str(P / "01_Overview.py"), title="Overview", icon=":material/space_dashboard:", default=True),
        st.Page(str(P / "02_Datasets.py"), url_path="datasets", title="Datasets", icon=":material/photo_library:"),
        st.Page(str(P / "03_Model_Explorer.py"), url_path="model", title="Model Explorer", icon=":material/account_tree:"),
    ],
    "Experiments": [
        st.Page(str(P / "04_Experiment_Analytics.py"), url_path="analytics", title="Experiment Analytics", icon=":material/monitoring:"),
        st.Page(str(P / "11_Experiment_Tracking.py"), url_path="tracking", title="Experiment Tracking", icon=":material/checklist:"),
        st.Page(str(P / "05_Category_Analysis.py"), url_path="category", title="Category Analysis", icon=":material/category:"),
        st.Page(str(P / "06_Defect_Analysis.py"), url_path="defects", title="Defect Analysis", icon=":material/troubleshoot:"),
        st.Page(str(P / "10_Experiment_Comparison.py"), url_path="comparison", title="Method Comparison", icon=":material/compare_arrows:"),
    ],
    "System": [
        st.Page(str(P / "07_Resource_Monitor.py"), url_path="resources", title="Resource Monitor", icon=":material/memory:"),
    ],
    "Proposed research": [
        st.Page(str(P / "08_QARS_Research.py"), url_path="qars", title="QARS", icon=":material/verified:"),
        st.Page(str(P / "09_PCV_Research.py"), url_path="pcv", title="PCV-PatchCore", icon=":material/tune:"),
    ],
}
nav = st.navigation(pages)
sidebar.render()
nav.run()
