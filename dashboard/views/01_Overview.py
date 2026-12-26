"""Executive overview: project, KPIs (Completed categories only), progress and milestones."""

from html import escape

import streamlit as st

from dashboard import config, state
from dashboard.components import header, metric_cards as mc, status, tables
from dashboard.services import experiment_reader as er, metrics as M, project_status as ps
from dashboard.services.project_status import ModuleStatus

header.page_header("Research overview", config.PROJECT_TITLE)

ad1 = state.ad1_data()
manifest = config.benchmark_categories(config.AD1_BENCHMARK)
procs = state.processes()
modules = [ModuleStatus(**m) for m in state.module_status()]

if ad1 is None:
    st.markdown(status.notice("No AD1 experiment folder found under <b>results/patchcore</b>. Run the "
                              "PatchCore baseline to populate this page.", "warn"), unsafe_allow_html=True)
    st.stop()

agg = M.aggregate(ad1.records, len(manifest))
running = ad1.records[ad1.records["status"] == er.RUNNING]["category"].tolist()
done = er.completed(ad1.records)

# ---------------------------------------------------------------- project information
left, right = st.columns([3, 2], gap="large")
with left:
    first = done.iloc[0] if len(done) else None
    model = (f"PatchCore · {first['backbone']} · input {first['input_size']} · "
             f"seed {mc.fmt_value(first['seed'], '{:.0f}')} · {first['device']}") if first is not None else "PatchCore (no completed run yet)"
    exp_state = (f"Running: {', '.join(running)}" if running else
                 "Idle (no active run_patchcore.py process)")
    rows = {
        "Objective": config.PROJECT_OBJECTIVE,
        "Current phase": ps.current_phase(agg["completed"], agg["total_categories"], running),
        "Baseline model": model,
        "Active dataset": f"MVTec AD (mvtec_ad1) · {len(manifest)} categories",
        "Experiment": f"<code>{escape(ad1.name)}</code>",
        "Experiment status": exp_state,
        "Config fingerprint": ", ".join(f"<code>{h}</code>" for h in agg.get("config_hashes", [])) or "—",
        "Last data refresh": state.last_refresh(),
    }
    st.markdown("<div class='q-kv'>" + "".join(
        f"<div class='k'>{escape(k)}</div><div class='v'>{v if k in ('Experiment', 'Config fingerprint') else escape(str(v))}</div>"
        for k, v in rows.items()) + "</div>", unsafe_allow_html=True)
with right:
    st.markdown(status.notice(
        "<b>Integrity.</b> Every number on this page is computed from result files written by "
        "<code>scripts/run_patchcore.py</code>. Aggregates use categories with a valid "
        "<code>COMPLETE.json</code> marker only; pending categories are never counted as zero. "
        "QARS and PCV-PatchCore are proposed research modules without results yet.", "info"),
        unsafe_allow_html=True)
    for w in agg["warnings"]:
        st.markdown(status.notice(escape(w), "warn"), unsafe_allow_html=True)

# ---------------------------------------------------------------- KPIs
header.section("Benchmark KPIs", f"MVTec AD · completed categories only (n = {agg['completed']})")
n = agg["completed"]
lim = (agg["aupro_limit"] or "aupro").replace("aupro@", "")
mc.cards([
    ("AD1 categories", str(agg["total_categories"]), "from configs/dataset.yaml"),
    ("Completed", str(n), f"{n / agg['total_categories']:.0%} of benchmark" if agg["total_categories"] else "", True),
    ("Pending", str(agg["pending"]), f"{len(running)} running" if running else "not completed yet"),
    ("Mean Image AUROC", mc.fmt_value(agg["mean_image_auroc"]), f"mean over {agg['n_with_image_auroc']} categories", True),
    ("Mean Pixel AUROC", mc.fmt_value(agg["mean_pixel_auroc"]), f"mean over {agg['n_with_pixel_auroc']} categories", True),
])
mc.cards([
    (f"Mean AUPRO@{lim}", mc.fmt_value(agg["mean_aupro"]), f"mean over {agg['n_with_aupro']} categories", True),
    ("Test images evaluated", mc.fmt_value(agg["total_test_images"], "{:,.0f}"), "labelled AD1 test images"),
    ("Total training time", mc.fmt_duration(agg["total_fit_s"]), "sum of fit wall time"),
    ("Avg inference time", mc.fmt_value(agg["mean_infer_s_per_image"], "{:.3f} s"), "per image, image-weighted"),
    ("Archived runs", str(len(ad1.archived)), "kept aside, excluded"),
])
if n and n < agg["total_categories"]:
    st.caption(f"Means cover {n} of {agg['total_categories']} categories and are not an AD1 benchmark result yet.")

# ---------------------------------------------------------------- progress
header.section("AD1 benchmark progress", "Status from completion markers, run_status.jsonl and live processes")
st.markdown(status.status_strip(list(zip(ad1.records["category"], ad1.records["status"]))), unsafe_allow_html=True)
st.progress(n / agg["total_categories"] if agg["total_categories"] else 0.0,
            text=f"{n} / {agg['total_categories']} categories completed")

c1, c2 = st.columns(2, gap="large")
with c1:
    header.section("AD2 benchmark status", "MVTec AD 2 (can, sheet_metal), separate protocol")
    ad2 = state.all_benchmark_data(config.AD2_BENCHMARK)
    if not ad2:
        st.caption("No AD2 experiment folders found.")
    for d in ad2:
        st.markdown(f"<code>{escape(d.name)}</code>", unsafe_allow_html=True)
        st.markdown(" ".join(f"{escape(c)} {status.badge(s)}" for c, s in zip(d.records['category'], d.records['status'])),
                    unsafe_allow_html=True)
        unv = d.records[d.records["status"] == er.UNVERIFIED]
        if len(unv):
            st.caption("Unverified = result files without a completion marker (pilot run); excluded from all aggregates.")
with c2:
    header.section("Research modules", "Derived from module docstrings in src/")
    for m in modules:
        if m.name in ps.QARS_MODULES + ps.PCV_MODULES + ("PatchCore baseline",):
            st.markdown(f"{status.badge(m.status)} &nbsp; {escape(m.name)} <span style='color:#6b7694'>"
                        f"· {escape(m.path)}</span>", unsafe_allow_html=True)

header.section("Research milestones")
ad2_counts = {"completed": 0, "unverified": 0}
for d in state.all_benchmark_data(config.AD2_BENCHMARK):
    ad2_counts["completed"] += int((d.records["status"] == er.COMPLETED).sum())
    ad2_counts["unverified"] += int((d.records["status"] == er.UNVERIFIED).sum())
ad2_counts["note"] = f"{ad2_counts['completed']} completed, {ad2_counts['unverified']} unverified pilot(s)"
ms = ps.milestones(agg["completed"], agg["total_categories"], ad2_counts, modules,
                   (config.INSPECTION_DIR / "summary.json").is_file())
st.markdown("".join(f"<div style='margin:0.25rem 0'>{status.badge(m['state'])} &nbsp; <b>{escape(m['milestone'])}</b>"
                    f" <span style='color:#6b7694'>· {escape(m['evidence'])}</span></div>" for m in ms),
            unsafe_allow_html=True)
