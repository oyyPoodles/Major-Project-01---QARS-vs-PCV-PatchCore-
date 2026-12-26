"""Per-category view: metrics, timings, resources, saved figures and score distributions."""

from html import escape
from pathlib import Path

import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, metric_cards as mc, status, tables
from dashboard.services import experiment_reader as er, metrics as M, resource_reader as rr
from dashboard.services.data_loader import get_nested

ad1 = state.ad1_data()
header.page_header("Category analysis", "One AD1 category in depth. Figures are the PNG files saved by the runner.")
if ad1 is None:
    st.stop()

recs = ad1.records
labels = {c: f"{c} · {s}" for c, s in zip(recs["category"], recs["status"])}
completed_cats = er.completed(recs)["category"].tolist()
default = completed_cats[0] if completed_cats else recs["category"].iloc[0]
cat = st.selectbox("Category", recs["category"].tolist(), index=recs["category"].tolist().index(default),
                   format_func=labels.get)
r = recs[recs["category"] == cat].iloc[0]
st.markdown(f"{status.badge(r['status'])} &nbsp; {escape(str(r['reason']))}", unsafe_allow_html=True)

if r["status"] != er.COMPLETED:
    st.markdown(status.notice(f"<b>{escape(cat)}</b> has no completed result yet, so no metrics are shown. "
                              "This page fills in automatically once its COMPLETE.json marker appears.", "info"),
                unsafe_allow_html=True)
    st.stop()

files = state.category_files(r["result_dir"])
met, meta, per = files["metrics"] or {}, files["metadata"] or {}, files["per_image"]
for e in files["errors"]:
    st.markdown(status.notice(escape(e), "warn"), unsafe_allow_html=True)
lim = (r.get("aupro_limit") or "aupro").replace("aupro", "AUPRO")

mc.cards([
    ("Image AUROC", mc.fmt_value(r["image_auroc"]), "", True),
    ("Pixel AUROC", mc.fmt_value(r["pixel_auroc"]), "", True),
    (lim, mc.fmt_value(r["aupro"]), f"{mc.fmt_value(r.get('n_regions'), '{:.0f}')} defect regions", True),
    ("Test images", mc.fmt_value(r["n_test"], "{:,.0f}"),
     f"{mc.fmt_value(r['n_test_normal'], '{:.0f}')} normal · {mc.fmt_value(r['n_test_anomalous'], '{:.0f}')} defective"),
    ("Memory bank", mc.fmt_value(r["memory_bank_size"], "{:,.0f}"), mc.fmt_value(r["memory_bank_mb"], "{:.0f} MB")),
])
_, wd = state.watchdog_log(r.get("resource_log_path"))
gap_note = (f"includes ~{wd['total_gap_s'] / 60:.0f} min suspended" if wd.get("total_gap_s", 0) > 60 else
            f"feature {mc.fmt_duration(r['feature_extraction_s'])} · coreset {mc.fmt_duration(r['coreset_s'])}")
mc.cards([
    ("Training (fit)", mc.fmt_duration(r["fit_s"]), gap_note),
    ("Inference", mc.fmt_value(r["infer_s_per_image"], "{:.3f} s/img"), f"kNN {mc.fmt_value(r['knn_s_per_image'], '{:.3f}')} s/img"),
    ("Peak RAM (run)", mc.fmt_value(r["peak_rss_mb"], "{:,.0f} MB"), "process RSS, historical"),
    ("Min free RAM (run)", mc.fmt_value(r["min_avail_ram_mb"], "{:,.0f} MB"), "system, during the run"),
    ("Fingerprint", str(r.get("config_hash") or "—"), f"seed {mc.fmt_value(r.get('seed'), '{:.0f}')} · {mc.fmt_value(r.get('torch_threads'), '{:.0f}')} threads"),
])

defects = M.group_table(met)
c1, c2 = st.columns([1, 1], gap="large")
with c1:
    header.section("Defect types", "Image AUROC per defect type vs all normal test images")
    if len(defects):
        st.plotly_chart(charts.dot_plot(defects, "image_auroc", "Image AUROC by defect type", y="group",
                                        low_flag="low_support"), config=charts.PLOT_CONFIG, key="ca_def")
        tables.show(defects[["group", "image_auroc", "n_anomalous", "n_normal", "low_support"]])
        if defects["low_support"].any():
            st.caption(f"Hollow markers: fewer than {config.LOW_SUPPORT_THRESHOLD} defective images.")
with c2:
    header.section("Score distribution", "per_image.csv")
    if per is not None:
        thr = get_nested(met, "thresholds", "image", "oracle_f1_test")
        st.plotly_chart(charts.histogram_by_label(per, "Image anomaly scores", thr,
                                                  "oracle-F1 threshold (test labels, optimistic)"),
                        config=charts.PLOT_CONFIG, key="ca_hist")
        st.plotly_chart(charts.box_by_group(per, "defect_type", "Scores by defect type"),
                        config=charts.PLOT_CONFIG, key="ca_box")

header.section("Saved figures", "Anomaly maps, ground-truth masks, original images and score histogram")
figs = files["figures"]
if not figs:
    st.caption("No figures were saved for this run.")


@st.dialog("Figure", width="large")
def enlarge(path: str) -> None:
    st.image(path, width="stretch")
    st.caption(str(Path(path).relative_to(config.PROJECT_ROOT)))


cols = st.columns(min(3, max(1, len(figs))))
for i, f in enumerate(figs):
    with cols[i % len(cols)]:
        st.image(f, caption=Path(f).name, width="stretch")
        if st.button("Enlarge", key=f"enl_{i}", width="stretch"):
            enlarge(f)
st.caption("examples_*.png: per defect type the highest-scoring defective image plus the two highest-scoring "
           "normal images; rows show the original image, ground-truth mask and anomaly map.")

header.section("Run resources", "Historical: recorded during this category's run")
ph = rr.metadata_resources(meta)
if len(ph):
    ph = ph.round(1)
    tables.show(ph, [c for c in ("phase", "wall_s", "rss_peak_mb", "rss_mean_mb", "process_cpu_mean_pct",
                                 "system_cpu_mean_pct", "system_ram_available_min_mb") if c in ph.columns])
df, s = state.watchdog_log(r.get("resource_log_path"))
if df is not None:
    st.plotly_chart(charts.line_history(df, "t_s", {"avail_mb": "free system RAM", "child_rss_mb": "run RSS"},
                                        "RAM during the run [MB]", "MB", "seconds since start", s["gaps"],
                                        hline=(800, "watchdog stop level")), config=charts.PLOT_CONFIG, key="ca_res")
else:
    st.caption("No watchdog resource log for this run (the earliest runs predate it).")

with st.expander("Per-image results"):
    if per is not None:
        st.dataframe(per, hide_index=True, width="stretch")
with st.expander("Resolved configuration (config_resolved.yaml)"):
    st.code(files["config"] or "not found", language="yaml")
