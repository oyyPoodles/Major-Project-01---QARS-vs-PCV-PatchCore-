"""Method comparison. A cell is filled only from real completed results; otherwise it reads 'pending'."""

from html import escape

import pandas as pd
import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, metric_cards as mc, status, tables
from dashboard.services import experiment_reader as er, metrics as M, project_status as ps

header.page_header("Method comparison", "Standard PatchCore, PatchCore + QARS, PCV-PatchCore, PCV-PatchCore + QARS. "
                   "Missing results are shown as pending, never as zero.")

ad1 = state.ad1_data()
done = er.completed(ad1.records) if ad1 is not None else pd.DataFrame()
manifest = config.benchmark_categories(config.AD1_BENCHMARK)
agg = M.aggregate(ad1.records, len(manifest)) if ad1 is not None else None
PENDING = "pending"


def v(x, fmt="{:.4f}"):
    return mc.fmt_value(x, fmt, missing=PENDING)


rows = [{
    "method": "Standard PatchCore",
    "results": f"{agg['completed']}/{agg['total_categories']} AD1 categories" if agg else PENDING,
    "Image AUROC": v(agg and agg["mean_image_auroc"]), "Pixel AUROC": v(agg and agg["mean_pixel_auroc"]),
    "AUPRO": v(agg and agg["mean_aupro"]),
    "Robustness (degradation)": PENDING, "Reliability": "n/a (no reliability score)", "Risk-coverage": PENDING,
    "Inference [s/img]": v(agg and agg["mean_infer_s_per_image"], "{:.3f}"),
    "Peak RAM [MB]": v(done["peak_rss_mb"].max() if len(done) else None, "{:,.0f}"),
}]
for name, prefix in (("PatchCore + QARS", "qars"), ("PCV-PatchCore", "pcv"), ("PCV-PatchCore + QARS", "pcv_qars")):
    n = len(ps.completed_result_dirs(prefix))
    rows.append({"method": name, "results": f"{n} completed result sets" if n else "none yet",
                 **{k: PENDING for k in ("Image AUROC", "Pixel AUROC", "AUPRO", "Robustness (degradation)",
                                         "Reliability", "Risk-coverage", "Inference [s/img]", "Peak RAM [MB]")}})
table = pd.DataFrame(rows)
st.dataframe(table, hide_index=True, width="stretch")
if agg and agg["completed"] < agg["total_categories"]:
    st.caption(f"PatchCore means cover {agg['completed']} of {agg['total_categories']} AD1 categories (partial). "
               "Robustness under degradation and risk-coverage need the degradation and QARS experiments, which "
               "have not been run.")
st.markdown(status.notice(
    "A comparison chart appears only when at least two methods have completed results on the same categories "
    "and protocol. Currently only the PatchCore baseline has results.", "info"), unsafe_allow_html=True)

available = [r for r in rows if r["Image AUROC"] != PENDING]
if len(available) >= 2:
    header.section("Comparison")
    long = table[table["Image AUROC"] != PENDING]
    st.dataframe(long, hide_index=True, width="stretch")
elif len(done):
    header.section("Baseline per category", "The reference all other methods will be compared against")
    tables.show(done, ["category", "image_auroc", "pixel_auroc", "aupro", "infer_s_per_image", "peak_rss_mb",
                       "config_hash"])
