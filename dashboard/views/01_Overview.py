"""Executive research overview: identity, KPIs (Completed categories only), progress, milestones, activity."""

from html import escape

import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, metric_cards as mc, research_diagrams, status, theme as T
from dashboard.services import experiment_reader as er, metrics as M, project_status as ps
from dashboard.services.project_status import ModuleStatus

header.page_header("Research Overview", config.PROJECT_TITLE)

ad1 = state.ad1_data()
manifest = config.benchmark_categories(config.AD1_BENCHMARK)
modules = [ModuleStatus(**m) for m in state.module_status()]

if ad1 is None:
    st.markdown(status.notice("No AD1 experiment folder found under <b>results/patchcore</b>. Run the "
                              "PatchCore baseline to populate this page.", "warn"), unsafe_allow_html=True)
    st.stop()

agg = M.aggregate(ad1.records, len(manifest))
running = ad1.records[ad1.records["status"] == er.RUNNING]["category"].tolist()
done = er.completed(ad1.records)
n, total = agg["completed"], agg["total_categories"]
lim = (agg["aupro_limit"] or "aupro").replace("aupro@", "")

# ---------------------------------------------------------------- identity panel (dark)
run_dot = T.GOOD if running else "#8C8C8C"
exp_status = f"Running · {', '.join(running)}" if running else "Idle · no active run"
st.markdown(
    "<div class='q-hero'>"
    f"<div><div class='lbl'>Project</div><div class='ttl'>{escape(config.PROJECT_NAME)}: reliability and "
    f"process-conditioned anomaly detection</div><div class='sub'>{escape(config.PROJECT_OBJECTIVE)}</div></div>"
    f"<div><div class='lbl'>Research phase</div><div class='val'>"
    f"{escape(ps.current_phase(n, total, running))}</div></div>"
    f"<div><div class='lbl'>Active benchmark</div><div class='val'>MVTec AD</div>"
    f"<div class='sub'>{len(manifest)} categories · <code style='background:#252525;color:#fff'>"
    f"{escape(ad1.name)}</code></div></div>"
    f"<div><div class='lbl'>Experiment status</div><div class='val'><span class='dot' style='background:{run_dot}'>"
    f"</span>{escape(exp_status)}</div><div class='sub'>fingerprint "
    f"{escape(', '.join(agg.get('config_hashes', [])) or '—')}</div></div>"
    "</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- KPIs
mc.cards([
    ("Completed categories", f"{n} / {total}", f"{n / total:.0%} of MVTec AD" if total else "", True),
    ("Mean Image AUROC", mc.fmt_value(agg["mean_image_auroc"]), f"over {agg['n_with_image_auroc']} completed", True),
    ("Mean Pixel AUROC", mc.fmt_value(agg["mean_pixel_auroc"]), f"over {agg['n_with_pixel_auroc']} completed", True),
    (f"Mean AUPRO@{lim}", mc.fmt_value(agg["mean_aupro"]), f"over {agg['n_with_aupro']} completed", True),
    ("Evaluated test images", mc.fmt_value(agg["total_test_images"], "{:,.0f}"), "labelled AD1 test images", True),
])
notes = []
if n and n < total:
    notes.append(f"Means cover {n} of {total} categories: a partial result, not yet the MVTec AD benchmark score.")
notes += agg["warnings"]
for w in notes:
    st.caption(w)

# ---------------------------------------------------------------- progress | milestone + latest
left, right = st.columns([3, 2], gap="large")
with left:
    header.section("MVTec AD benchmark progress", "Completed requires a valid COMPLETE.json marker")
    counts = ad1.records["status"].value_counts().to_dict()
    st.markdown("<div class='q-panel'>" + status.progress(counts, total) + "<div style='height:0.8rem'></div>"
                + status.status_strip(list(zip(ad1.records["category"], ad1.records["status"]))) + "</div>",
                unsafe_allow_html=True)

    header.section("MVTec AD 2 progress", "Separate protocol (regular-lighting training, test_public metrics)")
    ad2 = state.all_benchmark_data(config.AD2_BENCHMARK)
    if not ad2:
        st.caption("No AD2 experiment folders found.")
    for d in ad2:
        c2 = d.records["status"].value_counts().to_dict()
        items = "".join(f"<li>{status.badge(s)}<span class='t'>{escape(c)}</span><span class='m'>{escape(str(r))}</span></li>"
                        for c, s, r in zip(d.records["category"], d.records["status"], d.records["reason"]))
        st.markdown(f"<div class='q-panel'><div class='q-eyebrow'>{escape(d.name)}</div>"
                    + status.progress(c2, len(d.records)) + f"<ul class='q-list' style='margin-top:0.5rem'>{items}</ul></div>",
                    unsafe_allow_html=True)

with right:
    ad2_counts = {"completed": 0, "unverified": 0}
    for d in state.all_benchmark_data(config.AD2_BENCHMARK):
        ad2_counts["completed"] += int((d.records["status"] == er.COMPLETED).sum())
        ad2_counts["unverified"] += int((d.records["status"] == er.UNVERIFIED).sum())
    ad2_counts["note"] = f"{ad2_counts['completed']} completed, {ad2_counts['unverified']} unverified pilot(s)"
    ms = ps.milestones(n, total, ad2_counts, modules, (config.INSPECTION_DIR / "summary.json").is_file())
    current = next((m for m in ms if m["state"] == "in progress"), next((m for m in ms if m["state"] != "done"), None))

    header.section("Current milestone")
    if current:
        st.markdown(f"<div class='q-panel'><h4>{escape(current['milestone'])}</h4>{status.badge(current['state'])}"
                    f"<p style='margin-top:0.5rem'>Evidence: {escape(current['evidence'])}</p></div>",
                    unsafe_allow_html=True)
    st.markdown("<div class='q-panel'><ul class='q-list'>" + "".join(
        f"<li>{status.badge(m['state'])}<span class='t'>{escape(m['milestone'])}</span></li>" for m in ms)
        + "</ul></div>", unsafe_allow_html=True)

    header.section("Latest completed experiment")
    if len(done):
        last = done.sort_values("finished_at").iloc[-1]
        header.kv({"Category": last["category"], "Finished": str(last["finished_at"]).replace("T", " "),
                   "Image AUROC": mc.fmt_value(last["image_auroc"]), "Pixel AUROC": mc.fmt_value(last["pixel_auroc"]),
                   f"AUPRO@{lim}": mc.fmt_value(last["aupro"]), "Training (fit)": mc.fmt_duration(last["fit_s"]),
                   "Peak RAM": mc.fmt_value(last["peak_rss_mb"], "{:,.0f} MB"),
                   "Fingerprint": f"<code>{escape(str(last['config_hash']))}</code>"}, raw_keys=("Fingerprint",))
    else:
        st.caption("No category has completed yet.")

# ---------------------------------------------------------------- category performance
header.section("Category performance comparison", f"Completed categories · Image AUROC, Pixel AUROC, AUPRO@{lim}")
if len(done):
    long = done.melt(id_vars="category", value_vars=["image_auroc", "pixel_auroc", "aupro"], var_name="metric",
                     value_name="value").dropna()
    long["metric"] = long["metric"].map({"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC",
                                         "aupro": f"AUPRO@{lim}"})
    fig = charts.grouped_dots(long, "category", "value", "metric", ["Image AUROC", "Pixel AUROC", f"AUPRO@{lim}"],
                              "Per-category metrics", "metric value")
    st.plotly_chart(fig, config=charts.PLOT_CONFIG, theme=None, key="ov_perf")
    st.caption("Axis zoomed to the observed range; marker shape and tone identify the metric. Exact values on hover "
               "and in Experiment Analytics.")
else:
    st.caption("Appears once the first category completes.")

# ---------------------------------------------------------------- activity | modules
a, b = st.columns([3, 2], gap="large")
with a:
    header.section("Recent experiment activity", "run_status.jsonl, newest first")
    ev = [e for e in ad1.events if isinstance(e, dict)][-10:][::-1]
    if ev:
        def _line(e: dict) -> str:
            kind = str(e.get("event", "?"))
            lab = {"complete": "Completed", "start": "Running", "failed": "Failed"}.get(kind, kind)
            extra = f" · Image AUROC {e['image_auroc']:.4f}" if isinstance(e.get("image_auroc"), (int, float)) else ""
            extra += f" · {mc.fmt_duration(e['seconds'])}" if isinstance(e.get("seconds"), (int, float)) else ""
            return (f"<li>{status.badge(lab)}<span class='t'>{escape(str(e.get('category', '?')))}</span>"
                    f"<span class='m'>{escape(kind)} · {escape(str(e.get('time', '')).replace('T', ' '))}"
                    f"{escape(extra)}</span></li>")
        st.markdown("<div class='q-panel'><ul class='q-list'>" + "".join(_line(e) for e in ev) + "</ul></div>",
                    unsafe_allow_html=True)
    else:
        st.caption("No run events recorded.")
with b:
    header.section("Research module status", "Derived from module docstrings in src/")
    shown = [m for m in modules if m.name in ps.QARS_MODULES + ps.PCV_MODULES + ("PatchCore baseline",)]
    st.markdown("<div class='q-panel'><ul class='q-list'>" + "".join(
        f"<li>{status.badge(m.status)}<span class='t'>{escape(m.name)}</span></li>" for m in shown)
        + "</ul></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- workflow
header.section("Research workflow", "How the baseline, QARS and PCV-PatchCore fit together")
research_diagrams.workflow()
st.markdown(status.notice(
    "<b>Integrity.</b> Every number on this page is computed from files written by <code>scripts/run_patchcore.py</code>. "
    "Aggregates use categories with a valid <code>COMPLETE.json</code> only; pending categories are never counted as "
    "zero. QARS and PCV-PatchCore are proposed modules without results.", "info"), unsafe_allow_html=True)
