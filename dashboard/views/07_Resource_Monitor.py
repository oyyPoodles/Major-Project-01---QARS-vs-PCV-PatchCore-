"""Live machine statistics (psutil) kept separate from historical run resource logs.
Observation only: this page never launches, signals or stops a process."""

import time
from collections import deque
from datetime import datetime, timedelta
from html import escape

import pandas as pd
import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, metric_cards as mc, status, tables
from dashboard.services import experiment_reader as er, resource_reader as rr

header.page_header("Resource Monitor", "Top: live values of this machine now. Bottom: values recorded during past "
                   "runs. The two are never mixed.")

HIST_KEY = "q_live_hist"
c1, c2 = st.columns([1, 3])
with c1:
    every = st.select_slider("Live refresh (s)", options=[2, 5, 10, 30], value=5, key="q_live_every")

# ===================================================================== LIVE
header.section("Live machine", "Current values · psutil, sampled while this page is open")


@st.fragment(run_every=timedelta(seconds=every))
def live() -> None:
    snap = rr.live_snapshot()
    hist = st.session_state.setdefault(HIST_KEY, deque(maxlen=720))
    hist.append(snap)
    mc.cards([
        ("CPU", f"{snap['cpu_pct']:.0f}%", f"{snap['cpu_physical']} cores / {snap['cpu_logical']} threads"),
        ("RAM used", f"{snap['ram_used_mb'] / 1024:.1f} GB", f"{snap['ram_pct']:.0f}% of {snap['ram_total_mb'] / 1024:.1f} GB"),
        ("RAM available", f"{snap['ram_available_mb']:,.0f} MB", "now"),
        ("Disk (project drive)", f"{snap.get('disk_pct', float('nan')):.0f}%",
         f"{snap.get('disk_free_gb', float('nan')):.0f} GB free"),
        ("Dashboard process", f"{snap['dashboard_rss_mb']:,.0f} MB", f"CPU {snap['dashboard_cpu_pct']:.0f}%"),
    ])
    h = pd.DataFrame(list(hist))
    h["t"] = [datetime.fromtimestamp(t) for t in h["time"]]   # local time
    a, b = st.columns(2)
    with a:
        st.plotly_chart(charts.line_history(h, "t", {"cpu_pct": "system CPU %"}, "CPU utilisation [%]", "%",
                                            height=250), config=charts.PLOT_CONFIG, theme=None, key="live_cpu")
    with b:
        st.plotly_chart(charts.line_history(h, "t", {"ram_available_mb": "available RAM"}, "Available RAM [MB]",
                                            "MB", height=250, hline=(800, "watchdog stop level")),
                        config=charts.PLOT_CONFIG, theme=None, key="live_ram")
    st.caption(f"{len(h)} live samples since this page was opened · last {time.strftime('%H:%M:%S')}")

    procs = state.processes()
    header.section("Active process status", "Live · run_patchcore.py runners and RAM watchdogs (observed, never controlled)")
    if not procs:
        st.markdown(status.notice("No experiment is running.", "info"), unsafe_allow_html=True)
    else:
        rows = [{"kind": p.kind, "pid": p.pid, "experiment": p.experiment_name or "—",
                 "categories": ", ".join(p.categories) or "all", "debug": p.debug,
                 "elapsed": mc.fmt_duration(p.elapsed_s), "rss_mb": round(p.rss_mb),
                 "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.started))} for p in procs]
        tables.show(pd.DataFrame(rows))
        wd = [p for p in procs if p.kind == "watchdog"]
        st.caption("Watchdog: " + (f"active (pid {wd[0].pid})" if wd else "not detected"))


live()

# ===================================================================== CUDA
header.section("Compute backend", "CUDA availability of the installed build and of completed runs")
tb = rr.torch_build_info()
ad1 = state.ad1_data()
done = er.completed(ad1.records) if ad1 is not None else pd.DataFrame()
init = sorted(set(done["cuda_initialized"].dropna().astype(bool))) if len(done) and "cuda_initialized" in done else []
header.kv({
    "Installed torch": tb["torch_version"] or "—",
    "CUDA in this build": {False: "no (CPU-only build)", True: f"yes ({tb.get('cuda_version')})", None: "unknown"}[tb["cuda_build"]],
    "CUDA initialised in completed runs": ("never" if init == [False] else
                                           "yes, in some runs" if True in init else "not recorded"),
    "How determined": "torch/version.py (torch is not imported) and runtime.cuda_initialized in metadata.json",
})

# ===================================================================== HISTORICAL
if ad1 is None or done.empty:
    st.caption("No completed runs.")
    st.stop()
header.section("Peak RAM of completed experiments", "Historical · recorded in metadata.json at the end of each run")
p1, p2 = st.columns([3, 2], gap="large")
with p1:
    st.plotly_chart(charts.bar_chart(done, "peak_rss_mb", "Peak process RAM per category [MB]", fmt=",.0f"),
                    config=charts.PLOT_CONFIG, theme=None, key="peak_ram")
with p2:
    tables.show(done.sort_values("peak_rss_mb", ascending=False),
                ["category", "peak_rss_mb", "min_avail_ram_mb", "memory_bank_size"])
    st.caption("Peak RSS of the run process and the lowest free system RAM seen during that run. "
               "These are past measurements, not current usage.")

header.section("Historical run resources", "Watchdog logs recorded during past runs · not the machine's current state")
last = done.sort_values("finished_at").iloc[-1]
st.markdown(f"Last completed: <b>{escape(last['category'])}</b> at {escape(str(last['finished_at']))} · peak RAM "
            f"{last['peak_rss_mb']:,.0f} MB · min free RAM {last['min_avail_ram_mb']:,.0f} MB", unsafe_allow_html=True)
with_logs = done[done["resource_log_path"].notna()]
if with_logs.empty:
    st.caption("No watchdog resource logs found in results/logs.")
    st.stop()
cat = st.selectbox("Run", with_logs["category"].tolist(), index=len(with_logs) - 1)
r = with_logs[with_logs["category"] == cat].iloc[0]
df, s = state.watchdog_log(r["resource_log_path"])
if df is None:
    st.caption(s.get("error"))
    st.stop()
mc.cards([
    ("Duration", mc.fmt_duration(s["duration_s"]), f"{s['n_samples']} samples"),
    ("Min free RAM", f"{s['min_avail_mb']:,.0f} MB", "system, during run"),
    ("Peak run RSS", f"{s['peak_child_rss_mb']:,.0f} MB", "watchdog measurement"),
    ("Max swap used", f"{s['max_swap_used_mb']:,.0f} MB", ""),
    ("Sampling gaps", mc.fmt_duration(s["total_gap_s"]) if s["gaps"] else "none", f"{len(s['gaps'])} gap(s) > {config.SAMPLE_GAP_S:.0f} s"),
])
if s["gaps"]:
    st.markdown(status.notice(f"The watchdog recorded no samples for {mc.fmt_duration(s['total_gap_s'])} in "
                              f"{len(s['gaps'])} gap(s), consistent with the machine being suspended. Wall-clock "
                              "timings of this run include that time.", "warn"), unsafe_allow_html=True)
st.plotly_chart(charts.line_history(df, "t_s", {"avail_mb": "free system RAM", "child_rss_mb": "run RSS"},
                                    "RAM [MB]", "MB", "seconds since start", s["gaps"], 300,
                                    (800, "watchdog stop level")), config=charts.PLOT_CONFIG, theme=None, key="hist_ram")
st.plotly_chart(charts.line_history(df, "t_s", {"sys_cpu_pct": "system CPU %"}, "System CPU [%]", "%",
                                    "seconds since start", s["gaps"], 240), config=charts.PLOT_CONFIG, theme=None, key="hist_cpu")
