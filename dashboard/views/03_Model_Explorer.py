"""PatchCore baseline: configuration actually used, pipeline diagram and memory-bank statistics."""

from html import escape

import streamlit as st

from dashboard import config, state
from dashboard.components import header, research_diagrams, status, tables
from dashboard.services import experiment_reader as er
from dashboard.services.data_loader import get_nested
from dashboard.services.project_status import ModuleStatus

header.page_header("Model Explorer", "PatchCore baseline (Roth et al., CVPR 2022) via Anomalib 2.9.1. Values come from "
                   "the resolved configuration and run metadata, not from this page.")

ad1 = state.ad1_data()
done = er.completed(ad1.records) if ad1 is not None else None
meta = None
if done is not None and len(done):
    files = state.category_files(done.iloc[0]["result_dir"])
    meta = files["metadata"]
exp_cfg, err = state.experiment_config(ad1.name) if ad1 is not None else (None, "no experiment")
base_cfg, _ = state.yaml_file("configs/patchcore.yaml")

m = (meta or {}).get("model", {}) or {}
rt = (meta or {}).get("runtime", {}) or {}
inp = (meta or {}).get("input", {}) or {}
header.section("Architecture", "Training builds the memory bank from nominal images; test images are scored against it")
research_diagrams.patchcore(size_hw=inp.get("size_hw"), grid_hw=get_nested(meta, "fit", "feature_grid_hw"),
                            dim=get_nested(meta, "fit", "feature_dim"), ratio=m.get("coreset_sampling_ratio"),
                            k=m.get("num_neighbors"), sigma=4)   # sigma: Anomalib PatchCore default (src/models/patchcore.py)

left, right = st.columns([3, 2], gap="large")
with left:
    header.section("Configuration in use", "metadata.json of a completed category (fallback: configs/)")
    rows = [
        ("Backbone", m.get("backbone") or get_nested(base_cfg, "model", "backbone")),
        ("Pretrained weights", "ImageNet (torchvision weights via timm)" if m.get("pre_trained", True) else "none"),
        ("Feature layers", ", ".join(m.get("layers") or get_nested(base_cfg, "model", "layers", default=[]) or [])),
        ("Input", f"{inp.get('mode', '?')} {inp.get('size_hw', '')} (aspect ratio preserved: "
                  f"{inp.get('aspect_ratio_preserved', '?')})"),
        ("Coreset sampling ratio", m.get("coreset_sampling_ratio")),
        ("Nearest neighbours (k)", m.get("num_neighbors")),
        ("Candidate cap", m.get("max_candidate_patches") or "none (all patches)"),
        ("Seed", (meta or {}).get("seed")),
        ("Device", rt.get("device")),
        ("Torch threads", rt.get("torch_num_threads")),
        ("Coreset implementation", rt.get("coreset_impl")),
        ("Runtime overlay", rt.get("runtime_overlay")),
        ("CUDA initialised", rt.get("cuda_initialized")),
        ("Config fingerprint", (meta or {}).get("config_hash")),
    ]
    header.kv(dict(rows))
    if meta is None:
        st.caption("No completed category yet: values fall back to configs/patchcore.yaml.")
    with st.expander("Experiment config file"):
        st.code(open(config.CONFIGS_DIR / "experiments" / f"{ad1.name}.yaml", encoding="utf-8").read()
                if ad1 is not None and (config.CONFIGS_DIR / "experiments" / f"{ad1.name}.yaml").is_file()
                else (err or "not found"), language="yaml")

with right:
    header.section("Stage summary", "What each stage contributes")
    st.markdown("<div class='q-panel'><ul class='q-list'>"
                "<li><span class='t'>Feature extraction</span><span class='m'>frozen backbone; no training of weights</span></li>"
                "<li><span class='t'>Patch embedding</span><span class='m'>local neighbourhood aggregation of layer2+3</span></li>"
                "<li><span class='t'>Coreset</span><span class='m'>subsamples nominal patches to bound memory and search time</span></li>"
                "<li><span class='t'>Memory bank</span><span class='m'>the entire learned model: nominal patch features</span></li>"
                "<li><span class='t'>Scoring</span><span class='m'>distance to nearest nominal patch → anomaly map → image score</span></li>"
                "</ul></div>", unsafe_allow_html=True)
    if meta is not None:
        header.kv({"Feature grid": "×".join(map(str, get_nested(meta, "fit", "feature_grid_hw") or [])) or None,
                   "Feature dimension": get_nested(meta, "fit", "feature_dim"),
                   f"Candidate patches ({done.iloc[0]['category']})": f"{get_nested(meta, 'fit', 'n_candidates'):,}"
                   if get_nested(meta, "fit", "n_candidates") else None,
                   "Effective sampling ratio": f"{get_nested(meta, 'fit', 'effective_sampling_ratio'):.4f}"
                   if get_nested(meta, "fit", "effective_sampling_ratio") else None})

header.section("Memory bank per completed category")
if done is not None and len(done):
    tables.show(done, ["category", "n_train", "memory_bank_size", "memory_bank_mb", "feature_extraction_s",
                       "coreset_s", "fit_s", "coreset_impl", "config_hash"])
else:
    st.caption("No completed categories yet.")

header.section("Research modules", "QARS and PCV-PatchCore are proposed, not implemented")
mods = [ModuleStatus(**x) for x in state.module_status()]
st.markdown("<div class='q-panel'><ul class='q-list'>" + "".join(
    f"<li>{status.badge(x.status)}<span class='t'>{escape(x.name)}</span><span class='m'>{escape(x.path)}</span></li>"
    for x in mods) + "</ul></div>", unsafe_allow_html=True)
