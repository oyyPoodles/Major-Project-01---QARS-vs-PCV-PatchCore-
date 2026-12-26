"""Sidebar: experiment selector, refresh controls and the file-change watcher."""

from __future__ import annotations

from datetime import timedelta

import streamlit as st

from dashboard import config, state
from dashboard.services import experiment_reader as er


def _status_panel() -> None:
    """Compact project status, computed from the same readers as the pages (Completed = valid marker)."""
    rows = []
    try:
        ad1 = state.ad1_data()
        if ad1 is not None:
            n_total = len(config.benchmark_categories(config.AD1_BENCHMARK))
            n_done = int((ad1.records["status"] == er.COMPLETED).sum())
            running = ad1.records[ad1.records["status"] == er.RUNNING]["category"].tolist()
            rows += [("AD1 completed", f"{n_done} / {n_total}"),
                     ("Running", ", ".join(running) if running else "none")]
        ad2 = state.all_benchmark_data(config.AD2_BENCHMARK)
        if ad2:
            recs = [s for d in ad2 for s in d.records["status"]]
            rows.append(("AD2 completed", f"{recs.count(er.COMPLETED)} · {recs.count(er.UNVERIFIED)} unverified"))
        rows.append(("Datasets", "MVTec AD · AD 2"))
    except Exception as exc:  # noqa: BLE001 - the sidebar must never break a page
        rows.append(("Status", f"unavailable ({type(exc).__name__})"))
    st.markdown("<div class='q-side-status'>" + "".join(
        f"<div class='row'><span>{k}</span><b>{v}</b></div>" for k, v in rows) + "</div>", unsafe_allow_html=True)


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
        st.markdown("<div class='q-eyebrow'>Project status</div>", unsafe_allow_html=True)
        _status_panel()

        exps = state.experiments()
        if exps:
            names = [e.name for e in exps]
            cur = st.session_state.get(state.SESSION_EXPERIMENT, config.DEFAULT_AD1_EXPERIMENT)
            idx = names.index(cur) if cur in names else 0
            st.selectbox("Experiment", names, index=idx, key=state.SESSION_EXPERIMENT,
                         help="Benchmark experiments found under results/patchcore (smoke/debug runs excluded).")
        else:
            st.warning("No experiment results found under results/patchcore.")

        auto = st.toggle("Auto-refresh on new results", value=st.session_state.get("q_auto", True), key="q_auto",
                         help="Re-render automatically when result files change. Each page header also has a "
                              "Refresh button.")
        interval = st.select_slider("Check interval (s)", options=list(config.REFRESH_CHOICES),
                                    value=st.session_state.get("q_interval", config.DEFAULT_REFRESH_S),
                                    key="q_interval", disabled=not auto)
        if "q_last_refresh" not in st.session_state:
            state.mark_refreshed()
        if auto:
            _watch_for_changes(int(interval))
        st.markdown("<div class='q-side-foot'>Reads project files only. Never launches, stops or "
                    "modifies experiments.</div>", unsafe_allow_html=True)
