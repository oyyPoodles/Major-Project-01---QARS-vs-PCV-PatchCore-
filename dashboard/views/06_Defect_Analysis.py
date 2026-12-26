"""Defect-level analysis across completed categories: defect types, region sizes, errors."""

from html import escape

import pandas as pd
import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, status, tables
from dashboard.services import experiment_reader as er, metrics as M
from dashboard.services.data_loader import get_nested

ad1 = state.ad1_data()
header.page_header("Defect Analysis", "Breakdowns stored in metrics.json and per_image.csv. Nothing is inferred: "
                   "metrics that are not stored are not shown.")
if ad1 is None:
    st.stop()
done = er.completed(ad1.records)
if done.empty:
    st.info("No completed categories yet.")
    st.stop()

LOW = config.LOW_SUPPORT_THRESHOLD
cats = st.multiselect("Categories", done["category"].tolist(), default=done["category"].tolist())
type_rows, size_rows, conf_rows = [], [], []
per_images = {}
for _, r in done[done["category"].isin(cats)].iterrows():
    f = state.category_files(r["result_dir"])
    met = f["metrics"] or {}
    g = M.group_table(met).assign(category=r["category"])
    type_rows.append(g)
    size_rows.append(M.region_size_table(met).assign(category=r["category"]))
    c = M.confusion_table(met)
    if len(c):
        conf_rows.append(c.assign(category=r["category"]))
    if f["per_image"] is not None:
        per_images[r["category"]] = (f["per_image"], get_nested(met, "thresholds", "image", "oracle_f1_test"))
types = pd.concat(type_rows, ignore_index=True) if type_rows else pd.DataFrame()
sizes = pd.concat(size_rows, ignore_index=True) if size_rows else pd.DataFrame()
if types.empty:
    st.info("Select at least one category.")
    st.stop()

all_types = sorted(types["group"].unique())
sel_types = st.multiselect("Defect types", all_types, default=all_types)
types_v = types[types["group"].isin(sel_types)].copy()
types_v["label"] = types_v["category"] + " · " + types_v["group"]

tabs = st.tabs(["Defect types", "Defect size", "Score distributions", "Errors (FP / FN)"])
with tabs[0]:
    st.plotly_chart(charts.dot_plot(types_v, "image_auroc", "Image AUROC by defect type", y="label",
                                    low_flag="low_support"), config=charts.PLOT_CONFIG, theme=None, key="da_types")
    st.caption(f"Each defect type is scored against all normal test images of its category. Hollow markers rest on "
               f"fewer than {LOW} defective images.")
    tables.show(types_v[["category", "group", "image_auroc", "n_anomalous", "n_normal", "low_support"]])
    st.caption("Pixel-level AUPRO per defect type is not stored by the runner, so it is not shown.")

with tabs[1]:
    if sizes.empty:
        st.caption("No region-size breakdown stored.")
    else:
        sizes["regions"] = sizes["n_regions"].astype("Int64").astype(str)
        st.plotly_chart(charts.grouped_bar(sizes, "category", "aupro", "size", ["small", "medium", "large"],
                                           "Localization (AUPRO) by defect-region size", "AUPRO", extra_hover="regions",
                                           low_flag="low_support", x_range=(0, 1)), config=charts.PLOT_CONFIG, theme=None,
                        key="da_sizes")
        b = sizes.iloc[0]
        st.caption(f"Region area at original resolution: small < {b['area_max_px']:.0f} px, medium "
                   f"{sizes.iloc[1]['area_min_px']:.0f}–{sizes.iloc[1]['area_max_px']:.0f} px, large ≥ "
                   f"{sizes.iloc[2]['area_min_px']:.0f} px. Hatched bars rest on fewer than {LOW} regions.")
        few = sizes[sizes["low_support"]]
        if len(few):
            st.markdown(status.notice("Low support: " + ", ".join(
                f"{escape(r['category'])}/{r['size']} ({int(r['n_regions'])} regions)" for _, r in few.iterrows())
                + ". Treat these values as anecdotal.", "warn"), unsafe_allow_html=True)
        tables.show(sizes[["category", "size", "aupro", "n_regions", "area_min_px", "area_max_px", "low_support"]])

with tabs[2]:
    if not per_images:
        st.caption("No per-image tables.")
    else:
        cat = st.selectbox("Category", list(per_images), key="da_dist_cat")
        per, thr = per_images[cat]
        per = per[per["defect_type"].isin(sel_types + ["good"])]
        st.plotly_chart(charts.box_by_group(per, "defect_type", f"{cat}: image scores by defect type"),
                        config=charts.PLOT_CONFIG, theme=None, key="da_box")
        st.caption("Gray = normal ('good') images; black = defective images (same encoding as the score histograms).")

with tabs[3]:
    st.markdown(status.notice(
        "<b>Threshold caveat.</b> The only stored image threshold for AD1 is <code>oracle_f1_test</code>, chosen on "
        "the test labels. Counts below are therefore optimistic and not a deployable operating point.", "warn"),
        unsafe_allow_html=True)
    if conf_rows:
        conf = pd.concat(conf_rows, ignore_index=True)
        allc = conf[conf["group"] == "all"]
        tables.show(allc[["category", "threshold_rule", "threshold", "tp", "fn", "fp", "tn", "tpr", "fpr", "f1"]])
    if per_images:
        cat = st.selectbox("List misclassified images for", list(per_images), key="da_err_cat")
        per, thr = per_images[cat]
        if thr is None:
            st.caption("No stored threshold.")
        else:
            fp = per[(per["label"] == 0) & (per["score"] >= thr)]
            fn = per[(per["label"] == 1) & (per["score"] < thr)]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**False positives** ({len(fp)}): normal images scored ≥ {thr:.3f}")
                tables.show(fp[["filename", "defect_type", "score"]])
            with c2:
                st.markdown(f"**False negatives** ({len(fn)}): defective images scored < {thr:.3f}")
                tables.show(fn[["filename", "defect_type", "score"]])
