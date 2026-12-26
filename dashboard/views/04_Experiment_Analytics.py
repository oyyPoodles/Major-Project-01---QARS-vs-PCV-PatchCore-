"""Experiment analytics across completed categories (performance, time, memory, correlation)."""

from html import escape

import streamlit as st

from dashboard import state
from dashboard.components import charts, header, metric_cards as mc, status, tables
from dashboard.services import experiment_reader as er, metrics as M

ad1 = state.ad1_data()
header.page_header("Experiment Analytics", f"{ad1.name if ad1 else '—'} · completed categories only. "
                   "Hover any mark for exact values; every chart has a table view.")
if ad1 is None:
    st.stop()
done = er.completed(ad1.records)
if done.empty:
    st.markdown(status.notice("No completed categories yet. Charts appear once a category writes its "
                              "<code>COMPLETE.json</code> marker.", "info"), unsafe_allow_html=True)
    st.stop()

summary, s_err = er.read_summary(ad1.path)
lim = (done["aupro_limit"].dropna().iloc[0] if done["aupro_limit"].notna().any() else "aupro").replace("aupro", "AUPRO")

# ------------------------------------------------ suspended-machine notes (from watchdog logs)
notes, susp = {}, {}
for _, r in done.iterrows():
    _, s = state.watchdog_log(r.get("resource_log_path"))
    if s.get("total_gap_s", 0) > 60:
        susp[r["category"]] = s["total_gap_s"]
        notes[r["category"]] = f"<br>includes ~{s['total_gap_s'] / 60:.0f} min with no samples (machine suspended)"

# ------------------------------------------------ filters
f1, f2 = st.columns([3, 2])
with f1:
    cats = st.multiselect("Categories", done["category"].tolist(), default=done["category"].tolist())
with f2:
    hl = st.multiselect("Highlight", cats, default=[], help="Highlighted categories stay black; others turn light gray.")
view = done[done["category"].isin(cats)]
if view.empty:
    st.info("Select at least one category.")
    st.stop()

agg = M.aggregate(view.assign(status=er.COMPLETED), len(view))
mc.cards([
    ("Categories shown", str(len(view)), "completed"),
    ("Mean Image AUROC", mc.fmt_value(agg["mean_image_auroc"]), "", True),
    ("Mean Pixel AUROC", mc.fmt_value(agg["mean_pixel_auroc"]), "", True),
    (f"Mean {lim}", mc.fmt_value(agg["mean_aupro"]), "", True),
    ("Mean fit time", mc.fmt_duration(view["fit_s"].mean()), "per category"),
    ("Mean peak RAM", mc.fmt_value(view["peak_rss_mb"].mean(), "{:,.0f} MB"), "process RSS"),
])
if susp:
    st.markdown(status.notice("Timing caveat: " + ", ".join(
        f"<b>{escape(c)}</b> includes ~{g / 60:.0f} min without watchdog samples (the machine was suspended)"
        for c, g in susp.items()) + ". Its fit/coreset wall time is not comparable; metrics are unaffected.",
        "warn"), unsafe_allow_html=True)

tabs = st.tabs(["Performance", "Training time", "Inference", "Memory bank & RAM", "Heatmap", "Correlation", "Table"])

with tabs[0]:
    c = st.columns(3)
    for col, (m, label) in zip(c, (("image_auroc", "Image AUROC"), ("pixel_auroc", "Pixel AUROC"), ("aupro", lim))):
        with col:
            st.plotly_chart(charts.dot_plot(view, m, label, hl), config=charts.PLOT_CONFIG, theme=None, key=f"perf_{m}")
    st.caption("Lollipop charts: the value axis is zoomed to the observed range (AUROC differences are small), so "
               "distances are not proportional to zero.")

with tabs[1]:
    st.plotly_chart(charts.stacked_bar(view, {"feature_extraction_s": "Feature extraction",
                                              "coreset_s": "Coreset selection"},
                                       "Training (fit) wall time by component [s]"),
                    config=charts.PLOT_CONFIG, theme=None, key="fit_stack")
    st.plotly_chart(charts.bar_chart(view, "fit_s", "Fit total [s]", hl, fmt=",.0f", note=notes),
                    config=charts.PLOT_CONFIG, theme=None, key="fit_total")

with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(charts.bar_chart(view, "infer_s_per_image", "Inference [s / image]", hl, fmt=".3f"),
                        config=charts.PLOT_CONFIG, theme=None, key="inf")
    with c2:
        st.plotly_chart(charts.bar_chart(view, "knn_s_per_image", "of which kNN search [s / image]", hl, fmt=".3f"),
                        config=charts.PLOT_CONFIG, theme=None, key="knn")

with tabs[3]:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(charts.bar_chart(view, "memory_bank_size", "Memory bank [entries]", hl, fmt=",.0f"),
                        config=charts.PLOT_CONFIG, theme=None, key="bank")
    with c2:
        st.plotly_chart(charts.bar_chart(view, "peak_rss_mb", "Peak process RAM [MB]", hl, fmt=",.0f"),
                        config=charts.PLOT_CONFIG, theme=None, key="ram")
    st.caption("Peak RAM is the process RSS recorded during the past run, not the machine's current usage "
               "(see Resource Monitor for live values).")

with tabs[4]:
    hm = M.heatmap_frame(view).rename(columns={"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC",
                                               "aupro": lim})
    st.plotly_chart(charts.heatmap(hm, "Performance by category"), config=charts.PLOT_CONFIG, theme=None, key="hm")
    st.caption("Single shared colour scale over all three metrics.")

with tabs[5]:
    opts_perf = {"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC", "aupro": lim}
    opts_res = {k: M.METRIC_LABELS[k] for k in M.RESOURCE_METRICS}
    c1, c2 = st.columns(2)
    with c1:
        y = st.selectbox("Performance metric", list(opts_perf), format_func=opts_perf.get)
    with c2:
        x = st.selectbox("Resource metric", list(opts_res), index=4, format_func=opts_res.get)
    r = M.correlation(view, x, y)
    st.plotly_chart(charts.scatter(view, x, y, opts_res[x], opts_perf[y], f"{opts_perf[y]} vs {opts_res[x]}"),
                    config=charts.PLOT_CONFIG, theme=None, key="corr")
    st.caption(f"Pearson r = {r:.2f} over n = {len(view)} categories. With this few points the coefficient is "
               "descriptive only; it is not evidence of a relationship." if r is not None
               else "Correlation needs at least 3 categories with non-constant values.")

with tabs[6]:
    tables.show(view, ["category", "image_auroc", "pixel_auroc", "aupro", "memory_bank_size", "fit_s",
                       "feature_extraction_s", "coreset_s", "infer_s_per_image", "knn_s_per_image",
                       "peak_rss_mb", "min_avail_ram_mb", "n_train", "n_test", "config_hash", "finished_at"])
    with st.expander("summary.csv as written by the runner"):
        if summary is not None:
            st.dataframe(summary, hide_index=True, width="stretch")
        else:
            st.caption(s_err)
