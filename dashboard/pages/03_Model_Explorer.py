"""PatchCore baseline: configuration actually used, pipeline diagram and memory-bank statistics."""

from html import escape

import streamlit as st

from dashboard import config, state
from dashboard.components import charts, header, status, tables
from dashboard.services import experiment_reader as er
from dashboard.services.data_loader import get_nested
from dashboard.services.project_status import ModuleStatus

header.page_header("Model explorer", "PatchCore baseline (Roth et al., CVPR 2022) via Anomalib 2.9.1. Values come from "
                   "the resolved configuration and run metadata, not from this page.")

ad1 = state.ad1_data()
done = er.completed(ad1.records) if ad1 is not None else None
meta = None
if done is not None and len(done):
    files = state.category_files(done.iloc[0]["result_dir"])
    meta = files["metadata"]
exp_cfg, err = state.experiment_config(ad1.name) if ad1 is not None else (None, "no experiment")
base_cfg, _ = state.yaml_file("configs/patchcore.yaml")

left, right = st.columns([2, 3], gap="large")
with left:
    header.section("Configuration in use", "metadata.json of a completed category (fallback: configs/)")
    m = (meta or {}).get("model", {}) or {}
    rt = (meta or {}).get("runtime", {}) or {}
    inp = (meta or {}).get("input", {}) or {}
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
    st.markdown("<div class='q-kv'>" + "".join(
        f"<div class='k'>{escape(k)}</div><div class='v'>{escape('—' if v is None else str(v))}</div>"
        for k, v in rows) + "</div>", unsafe_allow_html=True)
    if meta is None:
        st.caption("No completed category yet: values fall back to configs/patchcore.yaml.")
    with st.expander("Experiment config file"):
        st.code(open(config.CONFIGS_DIR / "experiments" / f"{ad1.name}.yaml", encoding="utf-8").read()
                if ad1 is not None and (config.CONFIGS_DIR / "experiments" / f"{ad1.name}.yaml").is_file()
                else (err or "not found"), language="yaml")

with right:
    header.section("Pipeline", "Solid = implemented and used for the reported results")
    fg = get_nested(meta, "fit", "feature_grid_hw") or []
    dim = get_nested(meta, "fit", "feature_dim")
    sz = inp.get("size_hw") or ["?", "?"]
    nodes = [
        dict(id="in", label="Input image", sub="original resolution", x=0, y=10, state="data"),
        dict(id="pre", label="Preprocessing", sub=f"resize {sz[0]}×{sz[1]} · ImageNet norm", x=0, y=9, state="implemented"),
        dict(id="bb", label="Wide ResNet-50-2", sub="frozen, ImageNet-pretrained", x=0, y=8, state="implemented"),
        dict(id="feat", label="Layer2 + Layer3 features", sub=f"grid {fg[0]}×{fg[1]}" if fg else "", x=0, y=7, state="implemented"),
        dict(id="emb", label="Patch embedding", sub=f"3×3 local pooling · {dim}-d" if dim else "3×3 local pooling", x=0, y=6, state="implemented"),
        dict(id="cs", label="Coreset selection", sub=f"k-center greedy · ratio {m.get('coreset_sampling_ratio', '?')}", x=0, y=5, state="implemented"),
        dict(id="mb", label="Memory bank", sub="nominal patch features", x=0, y=4, state="implemented"),
        dict(id="nn", label="Nearest-neighbour search", sub=f"k = {m.get('num_neighbors', '?')} (exact)", x=0, y=3, state="implemented"),
        dict(id="map", label="Anomaly score map", sub="Gaussian smoothing σ=4", x=0, y=2, state="implemented"),
        dict(id="ev", label="Image- and pixel-level evaluation", sub="AUROC · AUPRO", x=0, y=1, state="implemented"),
    ]
    edges = [(a["id"], b["id"]) for a, b in zip(nodes, nodes[1:])]
    st.plotly_chart(charts.flow_diagram(nodes, edges, height=760), config={"staticPlot": True}, key="pc_flow")

header.section("Memory bank per completed category")
if done is not None and len(done):
    tables.show(done, ["category", "n_train", "memory_bank_size", "memory_bank_mb", "feature_extraction_s",
                       "coreset_s", "fit_s", "coreset_impl", "config_hash"])
else:
    st.caption("No completed categories yet.")

header.section("Research modules", "QARS and PCV-PatchCore are proposed, not implemented")
mods = [ModuleStatus(**x) for x in state.module_status()]
st.markdown("".join(f"<div style='margin:0.25rem 0'>{status.badge(x.status)} &nbsp; {escape(x.name)} "
                    f"<span style='color:#6b7694'>· {escape(x.path)}</span></div>" for x in mods),
            unsafe_allow_html=True)
