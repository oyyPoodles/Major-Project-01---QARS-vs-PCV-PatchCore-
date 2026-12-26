"""Experiment tracking: status of every category from markers, run events and live processes."""

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, status, tables
from dashboard.services import experiment_reader as er
from dashboard.services.data_loader import read_jsonl, read_text_tail

header.page_header("Experiment Tracking", "A folder is never taken as proof of completion: Completed requires a "
                   "valid COMPLETE.json plus readable metadata and metrics.")

info = state.selected_experiment()
if info is None:
    st.stop()
bench = st.selectbox("Benchmark", info.benchmarks or [config.AD1_BENCHMARK]) if len(info.benchmarks) > 1 \
    else (info.benchmarks[0] if info.benchmarks else config.AD1_BENCHMARK)
data = state.experiment_data(info, bench)
recs = data.records

counts = recs["status"].value_counts()
DESC = {er.COMPLETED: "valid COMPLETE.json", er.RUNNING: "live runner process", er.UNVERIFIED: "results, no marker",
        er.INTERRUPTED: "started, not finished", er.FAILED: "failed or corrupt", er.PENDING: "not started"}
st.markdown("<div class='q-strip' style='grid-template-columns:repeat(auto-fill,minmax(150px,1fr))'>" + "".join(
    f"<div class='q-tile' style='border-left:3px solid {status.color_of(s)}'><div class='q-tile-status'>"
    f"{status.badge(s)}</div><div style='font-size:1.5rem;font-weight:650;margin-top:0.25rem'>{int(counts.get(s, 0))}"
    f"</div><div class='q-tile-status'>{DESC.get(s, '')}</div></div>" for s in er.STATUSES) + "</div>",
    unsafe_allow_html=True)
st.markdown(status.progress(counts.to_dict(), len(recs)), unsafe_allow_html=True)
with st.expander("Status rules"):
    st.markdown(er.__doc__.split("Status rules")[1].split("Only Completed")[0].replace("\n    ", "\n- ")
                if "Status rules" in (er.__doc__ or "") else "")

header.section("All categories", f"{data.name} / {bench}")
show = recs.copy()
show["checkpoint_rel"] = show.apply(lambda r: (str(Path(r["checkpoint"]).relative_to(config.PROJECT_ROOT))
                                               if r["checkpoint_exists"] else "—"), axis=1)
for c in ("log_path", "resource_log_path"):
    show[c] = show[c].map(lambda p: str(Path(p).relative_to(config.PROJECT_ROOT)) if isinstance(p, str) else "—")
GLYPH = {er.COMPLETED: "✓", er.RUNNING: "●", er.UNVERIFIED: "?", er.INTERRUPTED: "■", er.FAILED: "✕", er.PENDING: "○"}
show["status"] = show["status"].map(lambda x: f"{GLYPH.get(x, '·')} {x}")
cols = ["category", "status", "config_hash", "started_at", "finished_at", "image_auroc", "pixel_auroc", "aupro",
        "checkpoint_rel", "log_path", "resource_log_path", "reason"]
tables.show(show, cols, height=min(600, 38 * (len(show) + 1)))

running = recs[recs["status"] == er.RUNNING]
if len(running):
    st.markdown(status.notice("Running now: " + ", ".join(f"<b>{escape(c)}</b>" for c in running["category"])
                              + ". See Resource Monitor for live usage.", "info"), unsafe_allow_html=True)

header.section("Run details")
cat = st.selectbox("Category", recs["category"].tolist(), key="trk_cat")
r = recs[recs["category"] == cat].iloc[0]
st.markdown(f"{status.badge(r['status'])} &nbsp; {escape(str(r['reason']))}", unsafe_allow_html=True)
kv = {
    "Experiment": data.name, "Benchmark": bench, "Category": cat,
    "Config fingerprint": r.get("config_hash") or "—", "Marker fingerprint": r.get("marker_hash") or "—",
    "Started": r.get("started_at") or "—", "Finished": r.get("finished_at") or "—",
    "Result folder": r.get("result_dir") or "—",
    "Checkpoint": f"{r['checkpoint']} ({'present' if r['checkpoint_exists'] else 'not found'})",
    "Log": r.get("log_path") or "—", "Resource log": r.get("resource_log_path") or "—",
}
header.kv(kv)

c1, c2 = st.columns(2, gap="large")
with c1:
    if isinstance(r.get("log_path"), str):
        with st.expander("Run log (last 60 lines)"):
            txt, err = read_text_tail(r["log_path"], 60)
            st.code(txt or err or "", language="log")
with c2:
    df, s = state.watchdog_log(r.get("resource_log_path"))
    if df is not None:
        with st.expander("Resource log (watchdog, historical)"):
            st.plotly_chart(charts.line_history(df, "t_s", {"avail_mb": "free system RAM", "child_rss_mb": "run RSS"},
                                                "RAM during the run [MB]", "MB", "seconds since start",
                                                s["gaps"], 260, (800, "watchdog stop level")),
                            config=charts.PLOT_CONFIG, theme=None, key="trk_res")

header.section("Run events", "run_status.jsonl (append-only log written by the runner)")
ev = pd.DataFrame(data.events)
if ev.empty:
    st.caption("No events recorded.")
else:
    tables.show(ev.iloc[::-1], [c for c in ("time", "category", "event", "seconds", "config_hash", "device",
                                            "image_auroc") if c in ev.columns], height=300)
fails, _ = read_jsonl(info.path / "failures.jsonl")
if fails:
    header.section("Failures", "failures.jsonl")
    tables.show(pd.DataFrame(fails)[[c for c in ("time", "category", "config_hash", "error") if c in fails[0]]])
for e in data.errors:
    st.markdown(status.notice(escape(e), "warn"), unsafe_allow_html=True)

header.section("Archived runs", "Earlier runs moved aside instead of being overwritten; never aggregated")
tables.show(data.archived)
