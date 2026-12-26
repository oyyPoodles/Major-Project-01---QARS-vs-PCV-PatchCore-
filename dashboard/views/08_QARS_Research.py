"""QARS: proposed method. Shows the design and the real implementation status; no scores are invented."""

from html import escape

import pandas as pd
import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, status, tables
from dashboard.services import project_status as ps
from dashboard.services.project_status import ModuleStatus

header.page_header("Quality-Aware Reliability Scoring", "QARS: our proposed method (not a published method). Purpose: "
                   "assess how reliable each anomaly-detection prediction is under varying image quality, and "
                   "route uncertain predictions to human review.", kicker="Proposed research · QARS")

mods = {m["name"]: ModuleStatus(**m) for m in state.module_status()}
qmods = [mods[n] for n in ps.QARS_MODULES if n in mods]
n_impl = sum(m.implemented for m in qmods)
results = ps.completed_result_dirs("qars")
overall = "Implemented" if n_impl == len(qmods) else ("In progress" if n_impl else "Research design · not yet implemented")

st.markdown(status.notice(
    f"<b>Status: {escape(overall)}</b> ({n_impl}/{len(qmods)} components implemented, "
    f"{len(results)} completed QARS result sets). "
    "No reliability score has been computed, so none is shown. The score will <b>not be calibrated</b> until "
    "calibration experiments are run, and QARS is not expected to raise raw detection AUROC; its claimed benefit "
    "(risk-coverage, review workload) has to be shown experimentally.", "planned"), unsafe_allow_html=True)

header.section("Implementation status", "From module docstrings in src/ (updates automatically)")
st.markdown("".join(f"<div style='margin:0.3rem 0'>{status.badge(m.status)} &nbsp; <b>{escape(m.name)}</b> "
                    f"<span style='color:#6b7694'>· {escape(m.path)}</span></div>" for m in qmods),
                unsafe_allow_html=True)

cfg, err = state.yaml_file("configs/qars.yaml")
cfg = cfg or {}
indicators = cfg.get("quality_indicators", []) or []
stab = cfg.get("stability", {}) or {}

header.section("Planned components", "'In configs/qars.yaml' shows whether the design file already names it")
components = [
    ("Image quality assessment", "Per-image quality indicators feeding the reliability score", True),
    ("Blur estimation", "Sharpness via variance of the Laplacian", "sharpness_laplacian_var" in indicators),
    ("Laplacian variance", "Same indicator as blur estimation (Laplacian variance)", "sharpness_laplacian_var" in indicators),
    ("Noise estimation", "Image noise level estimate", "noise_estimate" in indicators),
    ("Brightness assessment", "Mean intensity", "brightness_mean" in indicators),
    ("Contrast assessment", "RMS contrast", "contrast_rms" in indicators),
    ("Exposure clipping", "Fraction of saturated / dark pixels", "exposure_clipping" in indicators),
    ("Entropy", "Intensity-histogram entropy", "entropy" in " ".join(indicators)),
    ("Prediction stability", f"Score variation under {stab.get('num_perturbations', '?')} perturbations "
                             f"({', '.join(stab.get('perturbations', []) or [])})", bool(stab)),
    ("Reliability score", f"Fusion method: {(cfg.get('fusion') or {}).get('method', '?')} (hypothesis; weights to be "
                          "fitted on validation data only)", "fusion" in cfg),
    ("Human-review recommendation", f"Review budgets {cfg.get('decision', {}).get('review_budget', '?')}",
     "decision" in cfg),
    ("Risk-coverage analysis", "Error rate vs fraction of predictions accepted automatically", True),
]
tables.show(pd.DataFrame([{"component": c, "description": d, "in configs/qars.yaml": bool(x), "status": "planned"}
                          for c, d, x in components]))
if "entropy" not in " ".join(indicators):
    st.caption("Entropy is not yet listed in configs/qars.yaml; it is a candidate indicator only.")

header.section("Planned architecture", "Proposed design: dashed boxes are not implemented")
nodes = [
    dict(id="img", label="Test image", x=0, y=3, state="data"),
    dict(id="pc", label="PatchCore", sub="anomaly score + map (implemented)", x=1.8, y=3.9, state="implemented"),
    dict(id="iqa", label="Image quality indicators", sub="blur · noise · brightness · contrast", x=1.8, y=3, state="planned"),
    dict(id="pert", label="Perturbed copies", sub="noise · brightness · shift", x=1.8, y=2.1, state="planned"),
    dict(id="stab", label="Prediction stability", sub="score variance", x=3.6, y=2.1, state="planned"),
    dict(id="fuse", label="Reliability score", sub="fusion (uncalibrated)", x=5.4, y=3, state="planned"),
    dict(id="dec", label="Accept / human review", sub="review budget", x=7.2, y=3, state="planned"),
    dict(id="rc", label="Risk-coverage evaluation", x=7.2, y=2.1, state="planned"),
]
edges = [("img", "pc"), ("img", "iqa"), ("img", "pert"), ("pert", "stab"), ("pc", "fuse"), ("iqa", "fuse"),
         ("stab", "fuse"), ("fuse", "dec"), ("dec", "rc")]
st.plotly_chart(charts.flow_diagram(nodes, edges, height=400, box_w=0.62, box_h=0.42), config={"staticPlot": True}, key="qars_flow")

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
