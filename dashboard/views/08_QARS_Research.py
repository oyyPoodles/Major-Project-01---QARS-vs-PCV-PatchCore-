"""QARS: proposed method. Shows the design (from configs/qars.yaml) and the real implementation status.
No reliability score is computed or invented here."""

from html import escape

import pandas as pd
import streamlit as st

from dashboard import config, state
from dashboard.components import header, research_diagrams, status, tables
from dashboard.services import project_status as ps
from dashboard.services.project_status import ModuleStatus

header.page_header("Quality-Aware Reliability Scoring", "QARS is our proposed method, not a published one. It "
                   "estimates how reliable each PatchCore prediction is under varying image quality and routes "
                   "uncertain predictions to human review.", tag="Proposed")

mods = {m["name"]: ModuleStatus(**m) for m in state.module_status()}
qmods = [mods[n] for n in ps.QARS_MODULES if n in mods]
n_impl = sum(m.implemented for m in qmods)
results = ps.completed_result_dirs("qars")
overall = "Implemented" if n_impl == len(qmods) else ("In progress" if n_impl else "Research design · not yet implemented")
cfg, err = state.yaml_file("configs/qars.yaml")
cfg = cfg or {}
indicators = cfg.get("quality_indicators", []) or []
stab = cfg.get("stability", {}) or {}
fusion = (cfg.get("fusion") or {}).get("method")
budgets = (cfg.get("decision") or {}).get("review_budget")

st.markdown(status.notice(
    f"<b>Status: {escape(overall)}</b> · {n_impl}/{len(qmods)} components implemented · {len(results)} completed "
    "QARS result sets. No reliability score has been computed, so none is shown. The score is <b>not calibrated</b> "
    "until calibration experiments are run, and QARS is not claimed to raise raw detection AUROC: its benefit "
    "(risk-coverage, review workload) must be shown experimentally.", "planned"), unsafe_allow_html=True)

o1, o2 = st.columns([3, 2], gap="large")
with o1:
    header.section("Research objective")
    st.markdown("<div class='q-panel'><p>Industrial anomaly detectors output a score for every image, but give no "
                "indication of when that score should not be trusted. Degraded inputs (blur, noise, poor exposure) "
                "can silently corrupt predictions.</p><p><b style='color:#111'>Hypothesis.</b> Combining image-quality "
                "indicators with prediction stability under small perturbations yields a reliability signal that "
                "lets a system accept confident predictions automatically and send uncertain ones to an inspector, "
                "lowering the error rate at a given review budget.</p></div>", unsafe_allow_html=True)
with o2:
    header.section("Implementation status", "From module docstrings in src/ (updates automatically)")
    st.markdown("<div class='q-panel'><ul class='q-list'>" + "".join(
        f"<li>{status.badge(m.status)}<span class='t'>{escape(m.name)}</span><span class='m'>{escape(m.path)}</span></li>"
        for m in qmods) + "</ul></div>", unsafe_allow_html=True)

header.section("Proposed architecture", "Design intent from the proposal and configs/qars.yaml")
research_diagrams.qars(stab.get("num_perturbations"), stab.get("perturbations"), fusion, budgets)

c1, c2 = st.columns(2, gap="large")
with c1:
    header.section("Image-quality indicators", "Listed in configs/qars.yaml (planned)")
    desc = {"sharpness_laplacian_var": "Sharpness · variance of the Laplacian (blur)",
            "brightness_mean": "Brightness · mean intensity", "contrast_rms": "Contrast · RMS contrast",
            "noise_estimate": "Noise · estimated noise level",
            "exposure_clipping": "Exposure · fraction of saturated / black pixels"}
    tables.show(pd.DataFrame([{"indicator": i, "measures": desc.get(i, "—"), "status": "planned"} for i in indicators]))
    st.caption("Candidate, not yet in the config: intensity-histogram entropy.")
with c2:
    header.section("Prediction stability", "How much the anomaly score moves under small, label-preserving changes")
    header.kv({"Perturbed copies per image": stab.get("num_perturbations"),
               "Perturbations": ", ".join(stab.get("perturbations", []) or []) or None,
               "Stability statistic": "score variance across copies (planned)",
               "Status": mods.get("Prediction stability").status if mods.get("Prediction stability") else "—"})

c3, c4 = st.columns(2, gap="large")
with c3:
    header.section("Reliability assessment")
    header.kv({"Fusion method": f"{fusion or '—'} (hypothesis, compared in ablations)",
               "Weights": "fitted on validation data only" if (cfg.get("fusion") or {}).get("weights") is None else "set",
               "Calibration": "none yet: score is NOT a probability",
               "Status": mods.get("QARS reliability score").status if mods.get("QARS reliability score") else "planned"})
with c4:
    header.section("Human-review workflow")
    header.kv({"Decision": "accept automatically, or route to human inspection",
               "Review budgets": ", ".join(f"{b:.0%}" for b in budgets) if budgets else None,
               "Rule": "lowest-reliability fraction of images is reviewed",
               "Status": "planned"})

header.section("Planned evaluation metrics", "None computed yet")
tables.show(pd.DataFrame([
    {"metric": "Risk-coverage curve / AURC", "question": "Error among auto-accepted predictions vs coverage", "status": "planned"},
    {"metric": "Error rate at review budget", "question": "Errors left after reviewing 5–30 % of images", "status": "planned"},
    {"metric": "Calibration (ECE, reliability diagram)", "question": "Is the score interpretable as confidence?", "status": "planned"},
    {"metric": "Image AUROC under degradation", "question": "How PatchCore degrades; QARS does not change AUROC", "status": "planned"},
    {"metric": "Ablations", "question": "Quality only vs stability only vs fused", "status": "planned"},
]))

header.section("Results", "Populated automatically from results/qars*/…/COMPLETE.json")
if results:
    st.write([str(p.relative_to(config.PROJECT_ROOT)) for p in results])
else:
    st.markdown(status.notice("No QARS results exist yet. When QARS experiments write completed result folders "
                              "under <code>results/qars…</code> (with a <code>COMPLETE.json</code> marker), they "
                              "will be listed here.", "info"), unsafe_allow_html=True)
with st.expander("configs/qars.yaml"):
    st.code(open(config.CONFIGS_DIR / "qars.yaml", encoding="utf-8").read() if (config.CONFIGS_DIR / "qars.yaml").is_file()
            else (err or "not found"), language="yaml")
