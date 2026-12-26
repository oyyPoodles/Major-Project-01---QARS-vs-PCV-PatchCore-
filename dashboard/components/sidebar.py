"""Sidebar: experiment selector, refresh controls and the file-change watcher."""

from __future__ import annotations

from datetime import timedelta

import streamlit as st

from dashboard import config, state
from dashboard.services import experiment_reader as er


def _watch_for_changes(interval: int) -> None:
    @st.fragment(run_every=timedelta(seconds=interval))
    def watcher():
        info = state.selected_experiment()
        if info is None:
            return
        bench = info.benchmarks[0] if info.benchmarks else config.AD1_BENCHMARK
        sig = (er.experiment_signature(info.path, bench),
               tuple((p.pid, tuple(p.categories)) for p in state.processes()))
        prev = st.session_state.get("q_watch_sig")
        st.session_state["q_watch_sig"] = sig
        if prev is not None and prev != sig:
            state.mark_refreshed()
            st.rerun(scope="app")
        st.caption(f"Watching for new results every {interval} s")

    watcher()


def render() -> None:
    with st.sidebar:
        if (config.ASSETS_DIR / "logo.png").is_file():
            st.image(str(config.ASSETS_DIR / "logo.png"), width=56)
        st.markdown(f"<div class='q-side-title'>{config.PROJECT_NAME}</div>"
                    "<div class='q-side-sub'>Research dashboard · read-only</div>", unsafe_allow_html=True)

        exps = state.experiments()
        if exps:
            names = [e.name for e in exps]
            cur = st.session_state.get(state.SESSION_EXPERIMENT, config.DEFAULT_AD1_EXPERIMENT)
            idx = names.index(cur) if cur in names else 0
            st.selectbox("Experiment", names, index=idx, key=state.SESSION_EXPERIMENT,
                         help="Benchmark experiments found under results/patchcore (smoke/debug runs excluded).")
        else:
            st.warning("No experiment results found under results/patchcore.")

        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Refresh data", width="stretch"):
                st.cache_data.clear()
                state.mark_refreshed()
                st.rerun()
        with c2:
            auto = st.toggle("Auto", value=st.session_state.get("q_auto", True), key="q_auto",
                             help="Re-render automatically when result files change.")
        interval = st.select_slider("Check interval (s)", options=list(config.REFRESH_CHOICES),
                                    value=st.session_state.get("q_interval", config.DEFAULT_REFRESH_S),
                                    key="q_interval")
        if "q_last_refresh" not in st.session_state:
            state.mark_refreshed()
        st.caption(f"Data loaded: {state.last_refresh()}")
        if auto:
            _watch_for_changes(int(interval))
        st.markdown("<div class='q-side-foot'>Reads project files only. Never launches, stops or "
                    "modifies experiments.</div>", unsafe_allow_html=True)
