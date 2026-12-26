"""PCV-PatchCore: research definition status. No architecture is invented here (see CLAUDE.md)."""

from html import escape

import pandas as pd
import streamlit as st

from dashboard import config, state
from dashboard.components import header, research_diagrams, status, tables
from dashboard.services import experiment_reader as er, project_status as ps
from dashboard.services.project_status import ModuleStatus

header.page_header("Process-Conditioned Visual Anomaly Detection",
                   "PCV-PatchCore: research objective is anomaly detection that stays reliable when the operating "
                   "(process) condition differs from training, e.g. unseen lighting in MVTec AD 2.",
                   tag="Proposed")

mods = {m["name"]: ModuleStatus(**m) for m in state.module_status()}
pcv = mods.get("PCV-PatchCore")
results = ps.completed_result_dirs("pcv")
st.markdown(status.notice(
    f"<b>Definition status: {escape(pcv.status if pcv else 'Missing')}</b> "
    f"(<code>{escape(pcv.path if pcv else 'src/models/pcv_patchcore.py')}</code>). The method has not been specified by "
    "the project team, so <b>no architecture is shown as decided</b>: the conditioning block below is a labelled gap, "
    f"not a design. Completed PCV result sets: {len(results)}. Nothing here is scientifically validated.",
    "warn"), unsafe_allow_html=True)

o1, o2 = st.columns([3, 2], gap="large")
with o1:
    header.section("Research objective")
    st.markdown("<div class='q-panel'><p>PatchCore learns a single model of normality from images taken under one "
                "operating condition. When the process condition changes (MVTec AD 2: test images under lighting "
                "never seen in training), normal variation can be mistaken for defects.</p><p><b style='color:#111'>"
                "Question.</b> Can explicit knowledge of the process condition make detection robust to unseen "
                "conditions, without losing accuracy on the seen condition?</p></div>", unsafe_allow_html=True)
with o2:
    header.section("Conditioning mechanism status")
    header.kv({"Definition": pcv.status if pcv else "Missing",
               "Source file": f"<code>{escape(pcv.path if pcv else 'src/models/pcv_patchcore.py')}</code>",
               "Mechanism": "UNDEFINED · none selected",
               "Context variable": "UNDEFINED",
               "Completed result sets": len(results)}, raw_keys=("Source file",))

header.section("Proposed architecture", "A framework skeleton: only the PatchCore blocks exist; hatched blocks are undecided")
research_diagrams.pcv()

c1, c2 = st.columns(2, gap="large")
with c1:
    header.section("Process-context representation", "Not decided · what the data offers today")
    try:
        recs = pd.concat([state.category_records(config.AD2_BENCHMARK, c)
                          for c in config.benchmark_categories(config.AD2_BENCHMARK)], ignore_index=True)
        cond = recs[recs["condition"].notna()].groupby(["split", "condition"]).size().unstack(fill_value=0)
        st.dataframe(cond, width="stretch")
        st.caption("MVTec AD 2 lighting conditions parsed from filenames. Training and validation contain only "
                   "'regular', so any conditioned training signal would need another source.")
    except Exception as exc:  # noqa: BLE001
        st.caption(f"Dataset not available: {exc}")
with c2:
    header.section("Planned conditioning mechanism")
    st.markdown("Not decided. docs/pcv_patchcore_open_questions.md lists examples for discussion only: "
                "per-condition memory banks, condition-aware feature normalisation, condition-dependent thresholds "
                "or score normalisation. **None is selected.**")
    header.section("Planned experiments")
    st.markdown("- Same backbone, coreset ratio and input size as the PatchCore baseline (fairness)\n"
                "- MVTec AD 2 protocol: train on regular-lighting train/good, thresholds from validation, "
                "metrics on test_public only, AUPRO@0.05\n"
                "- Report per lighting condition (seen vs unseen); private test splits are never scored locally")

header.section("Baseline for comparison", "PatchCore on MVTec AD 2 (the setting with process conditions)")
rows = []
for d in state.all_benchmark_data(config.AD2_BENCHMARK):
    for _, r in d.records.iterrows():
        rows.append({"experiment": d.name, "category": r["category"], "status": r["status"],
                     "image_auroc": r.get("image_auroc"), "pixel_auroc": r.get("pixel_auroc"),
                     "aupro": r.get("aupro"), "reason": r["reason"]})
if rows:
    tables.show(pd.DataFrame(rows))
    st.caption("Only Completed rows are valid baseline results. 'Unverified' rows are pilot outputs without a "
               "completion marker and are not used for comparison.")
else:
    st.caption("No AD2 PatchCore results yet.")

header.section("Ablation methodology", "Placeholders: filled only when PCV experiments exist")
tables.show(pd.DataFrame([{"ablation": a, "status": "pending definition", "result": "—"} for a in (
    "PatchCore baseline vs PCV-PatchCore (same protocol)",
    "Effect of the conditioning mechanism (once defined)",
    "Seen vs unseen process conditions",
    "PCV-PatchCore with / without QARS")]))

header.section("Open questions", "docs/pcv_patchcore_open_questions.md")
doc = config.DOCS_DIR / "pcv_patchcore_open_questions.md"
st.markdown(doc.read_text(encoding="utf-8") if doc.is_file() else "Document not found.")
