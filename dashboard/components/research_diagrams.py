"""The project's five technical diagrams. Text that depends on the run (input size, feature grid,
coreset ratio, k) is passed in from metadata.json; nothing numeric is hard-coded here.
Proposed parts use the 'proposed' style; undecided PCV parts use 'undefined' (CLAUDE.md: no invented design)."""

from __future__ import annotations

from typing import Optional

from dashboard.components import diagrams as D


def patchcore(size_hw=None, grid_hw=None, dim=None, ratio=None, k=None, sigma: Optional[float] = None) -> None:
    sz = f"{size_hw[0]}×{size_hw[1]}" if size_hw else "configured size"
    nodes = [
        dict(id="in", label="Input image", sub="RGB, original resolution", col=0, row=0, state="data"),
        dict(id="pre", label="Image preprocessing", sub=f"resize {sz} · ImageNet normalisation", col=1, row=0),
        dict(id="bb", label="Wide ResNet-50-2", sub="frozen, ImageNet-pretrained (torchvision)", col=2, row=0),
        dict(id="feat", label="Layer2 + Layer3 features",
             sub=f"feature grid {grid_hw[0]}×{grid_hw[1]}" if grid_hw else "mid-level feature maps", col=3, row=0),
        dict(id="emb", label="Patch embedding", sub=f"3×3 neighbourhood pooling · {dim}-d" if dim else
             "3×3 neighbourhood pooling", col=4, row=0),
        dict(id="cs", label="Coreset selection", sub=f"greedy k-center · ratio {ratio}" if ratio else "greedy k-center",
             col=4, row=1),
        dict(id="mb", label="Memory bank", sub="nominal patch features", col=3, row=1, state="emphasis"),
        dict(id="nn", label="Nearest-neighbour search", sub=f"exact, k = {k}" if k else "exact search", col=2, row=1),
        dict(id="map", label="Anomaly map generation",
             sub=f"patch distances, upsampled, Gaussian σ = {sigma:g}" if sigma else "patch distances, upsampled, smoothed",
             col=1, row=1),
        dict(id="ev", label="Image and pixel evaluation", sub="Image/Pixel AUROC · AUPRO", col=0, row=1, state="data"),
    ]
    edges = [("in", "pre"), ("pre", "bb"), ("bb", "feat"), ("feat", "emb"),
             dict(src="emb", dst="cs", sp=40, dp=40, label="train: nominal"),
             ("cs", "mb"), ("mb", "nn"),
             dict(src="emb", dst="nn", route="vhv", sp=-40, label="test patches"),
             ("nn", "map"), ("map", "ev")]
    groups = [dict(label="Feature extraction · training and test", members=["in", "pre", "bb", "feat", "emb"]),
              dict(label="Training · memory bank", members=["cs", "mb"]),
              dict(label="Test · scoring and evaluation", members=["nn", "map", "ev"])]
    D.render(nodes, edges, "PatchCore architecture (Roth et al., CVPR 2022)", groups, tag="Implemented",
             note="Values from metadata.json of a completed run")


def qars(n_perturb=None, perturbations=None, fusion=None, budgets=None) -> None:
    pert = ", ".join(perturbations) if perturbations else "planned perturbations"
    nodes = [
        dict(id="img", label="Test image", sub="single inspection image", col=0, row=1, state="data"),
        dict(id="pc", label="PatchCore baseline", sub="anomaly score + anomaly map", col=1, row=0),
        dict(id="iqa", label="Image-quality indicators", sub="sharpness · noise · brightness · contrast · clipping",
             col=1, row=1, state="proposed"),
        dict(id="pert", label="Perturbed copies", sub=f"{n_perturb or 'N'} × ({pert})", col=1, row=2, state="proposed"),
        dict(id="stab", label="Prediction stability", sub="score variation across copies", col=2, row=2, state="proposed"),
        dict(id="fuse", label="Reliability assessment", sub=f"fusion: {fusion or 'to be defined'} · uncalibrated",
             col=3, row=1, state="proposed"),
        dict(id="dec", label="Accept or human review", sub=f"review budget {budgets}" if budgets else "review budget",
             col=4, row=1, state="proposed"),
        dict(id="rc", label="Risk-coverage evaluation", sub="error vs automatic coverage", col=4, row=2, state="proposed"),
    ]
    edges = [("img", "pc"), ("img", "iqa"), ("img", "pert"), ("pert", "stab"),
             dict(src="pc", dst="fuse", dp=-20, label="score"), dict(src="iqa", dst="fuse"),
             dict(src="stab", dst="fuse", dp=20), ("fuse", "dec"), ("dec", "rc")]
    D.render(nodes, edges, "QARS proposed architecture", tag="Proposed · not implemented",
             note="Only the PatchCore block exists today")


def pcv() -> None:
    nodes = [
        dict(id="img", label="Image", sub="MVTec AD 2 category", col=0, row=0, state="data"),
        dict(id="ctx", label="Process context", sub="representation UNDEFINED (lighting is the only parsed variable)",
             col=0, row=1, state="undefined"),
        dict(id="fe", label="PatchCore features", sub="WRN-50-2, layer2 + layer3", col=1, row=0),
        dict(id="mech", label="Conditioning mechanism", sub="UNDEFINED · no design selected", col=2, row=0,
             state="undefined"),
        dict(id="score", label="Anomaly scoring", sub="rule depends on the mechanism", col=3, row=0, state="proposed"),
        dict(id="base", label="PatchCore baseline", sub="same backbone, no conditioning", col=3, row=1),
        dict(id="ev", label="Evaluation by condition", sub="seen vs unseen lighting · AD2 protocol", col=4, row=0,
             state="proposed"),
    ]
    edges = [("img", "fe"), ("fe", "mech"), dict(src="ctx", dst="mech", dp=18), ("mech", "score"),
             dict(src="score", dst="ev"), dict(src="base", dst="ev", dp=18, dashed=True, label="reference")]
    D.render(nodes, edges, "PCV-PatchCore proposed framework", tag="Proposed · mechanism undefined",
             note="Hatched blocks are open research questions, not designs")


def workflow() -> None:
    nodes = [
        dict(id="ds", label="MVTec AD · MVTec AD 2", sub="read-only Dataset/", col=0, row=0, state="data"),
        dict(id="reg", label="Dataset registry", sub="splits · labels · masks · lighting", col=1, row=0),
        dict(id="pc", label="PatchCore baseline", sub="per-category runs, CPU / GPU", col=2, row=0),
        dict(id="res", label="Baseline results", sub="AUROC · AUPRO · resources", col=3, row=0, state="data"),
        dict(id="qars", label="QARS", sub="reliability scoring on PatchCore outputs", col=2, row=1, state="proposed"),
        dict(id="pcv", label="PCV-PatchCore", sub="process-conditioned detection", col=2, row=2, state="undefined"),
        dict(id="cmp", label="Method comparison", sub="PatchCore · +QARS · PCV · PCV+QARS", col=4, row=1,
             state="proposed"),
    ]
    edges = [("ds", "reg"), ("reg", "pc"), ("pc", "res"),
             dict(src="pc", dst="qars", label="scores + maps"),
             dict(src="reg", dst="pcv", label="condition metadata", label_pos=0.8, label_side="left"),
             dict(src="res", dst="cmp", dp=-20), dict(src="qars", dst="cmp"), dict(src="pcv", dst="cmp", dp=20)]
    D.render(nodes, edges, "QARS vs PCV research workflow", tag="Implemented + proposed")


def dataset_pipeline() -> None:
    nodes = [
        dict(id="ds", label="Dataset/", sub="MVTec AD, MVTec AD 2 (read-only)", col=0, row=0, state="data"),
        dict(id="reg", label="Dataset registry", sub="(benchmark, category) index", col=1, row=0),
        dict(id="prot", label="Protocol selection", sub="AD1: train/good → test · AD2: regular train, val, test_public",
             col=2, row=0),
        dict(id="run", label="run_patchcore.py", sub="one category per command", col=3, row=0),
        dict(id="res", label="Result folder", sub="metrics.json · per_image.csv · figures", col=4, row=0, state="data"),
        dict(id="ok", label="Completion check", sub="COMPLETE.json + matching fingerprint", col=4, row=1),
        dict(id="dash", label="Dashboard aggregates", sub="Completed categories only", col=3, row=1, state="emphasis"),
        dict(id="ex", label="test_private* (AD2)", sub="labels withheld · never scored", col=2, row=1, state="excluded"),
    ]
    edges = [("ds", "reg"), ("reg", "prot"), ("prot", "run"), ("run", "res"), ("res", "ok"), ("ok", "dash"),
             dict(src="prot", dst="ex", dashed=True, label="excluded")]
    D.render(nodes, edges, "Dataset-to-experiment pipeline", tag="Implemented")
