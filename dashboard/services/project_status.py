"""Implementation status of research modules, derived from the source tree (not hardcoded).

A module counts as *implemented* only if its module docstring does not declare it a placeholder /
undefined and it does not consist of NotImplementedError stubs. Results count only if a results
folder holds a COMPLETE.json marker.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dashboard import config

PLACEHOLDER_TOKENS = ("placeholder", "not implemented", "not a defined method", "not defined",
                      "research definition missing")

MODULES = {
    "PatchCore baseline": "src/models/patchcore.py",
    "Coreset (exact chunked)": "src/models/coreset.py",
    "Tiling / input pipeline": "src/models/input_pipeline.py",
    "Image quality indicators": "src/quality/quality_metrics.py",
    "Image degradation": "src/augmentation/degradation.py",
    "Prediction stability": "src/stability/prediction_stability.py",
    "QARS reliability score": "src/reliability/qars.py",
    "Risk-coverage analysis": "src/evaluation/risk_coverage.py",
    "Ablation framework": "src/evaluation/ablation.py",
    "PCV-PatchCore": "src/models/pcv_patchcore.py",
}

QARS_MODULES = ("Image quality indicators", "Image degradation", "Prediction stability",
                "QARS reliability score", "Risk-coverage analysis")
PCV_MODULES = ("PCV-PatchCore",)


@dataclass
class ModuleStatus:
    name: str
    path: str
    exists: bool
    implemented: bool
    status: str
    docstring: Optional[str]


def module_status(name: str, rel_path: str, root: Path = config.PROJECT_ROOT) -> ModuleStatus:
    p = root / rel_path
    if not p.is_file():
        return ModuleStatus(name, rel_path, False, False, "Missing", None)
    try:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src)
    except (OSError, SyntaxError, ValueError):
        return ModuleStatus(name, rel_path, True, False, "Unreadable", None)
    doc = ast.get_docstring(tree) or ""
    head = doc[:2000].lower()
    placeholder = any(tok in head for tok in PLACEHOLDER_TOKENS)
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    stub = bool(funcs) and all(_is_stub(f) for f in funcs)
    no_code = not funcs and not any(isinstance(n, ast.ClassDef) for n in tree.body)
    if placeholder or stub or no_code:
        status = "Not defined" if "not defined" in head or "definition missing" in head else "Planned (placeholder)"
        return ModuleStatus(name, rel_path, True, False, status, doc or None)
    return ModuleStatus(name, rel_path, True, True, "Implemented", doc or None)


def _is_stub(fn: ast.AST) -> bool:
    body = [b for b in fn.body if not (isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant))]
    if not body:
        return True
    for b in body:
        if isinstance(b, ast.Raise):
            exc = b.exc
            nm = getattr(getattr(exc, "func", exc), "id", None)
            if nm == "NotImplementedError":
                continue
        if isinstance(b, ast.Pass):
            continue
        return False
    return True


def all_module_status(root: Path = config.PROJECT_ROOT) -> list[ModuleStatus]:
    return [module_status(n, p, root) for n, p in MODULES.items()]


def completed_result_dirs(prefix: str, root: Path = config.RESULTS_DIR) -> list[Path]:
    """Folders under results/ whose name starts with `prefix` and that hold a COMPLETE.json marker."""
    if not root.is_dir():
        return []
    out = []
    for d in root.iterdir():
        if d.is_dir() and d.name.lower().startswith(prefix.lower()):
            out += [m.parent for m in d.rglob("COMPLETE.json")]
    return out


def milestones(ad1_completed: int, ad1_total: int, ad2_summary: dict, modules: list[ModuleStatus],
               inspection_done: bool) -> list[dict]:
    st = {m.name: m for m in modules}
    qars_impl = sum(st[n].implemented for n in QARS_MODULES if n in st)
    pcv = st.get("PCV-PatchCore")

    def state(done: bool, partial: bool = False) -> str:
        return "done" if done else ("in progress" if partial else "planned")

    return [
        {"milestone": "Dataset inspection (AD1 + AD2)", "state": state(inspection_done),
         "evidence": "results/dataset_inspection/summary.json" if inspection_done else "not found"},
        {"milestone": "PatchCore baseline implementation", "state": state(st["PatchCore baseline"].implemented),
         "evidence": st["PatchCore baseline"].path},
        {"milestone": f"AD1 benchmark ({ad1_completed}/{ad1_total} categories)",
         "state": state(ad1_completed >= ad1_total > 0, ad1_completed > 0),
         "evidence": "COMPLETE.json markers"},
        {"milestone": f"AD2 benchmark ({ad2_summary.get('completed', 0)} completed category runs)",
         "state": state(False, ad2_summary.get("completed", 0) + ad2_summary.get("unverified", 0) > 0),
         "evidence": ad2_summary.get("note", "")},
        {"milestone": f"QARS ({qars_impl}/{len(QARS_MODULES)} components implemented)",
         "state": state(qars_impl == len(QARS_MODULES), qars_impl > 0),
         "evidence": "module docstrings in src/quality, src/stability, src/reliability, src/evaluation"},
        {"milestone": "PCV-PatchCore", "state": "definition missing" if pcv and pcv.status == "Not defined"
         else state(bool(pcv and pcv.implemented)),
         "evidence": "docs/pcv_patchcore_open_questions.md"},
        {"milestone": "Comparative study (PatchCore vs QARS vs PCV)", "state": "planned",
         "evidence": "requires QARS and PCV results"},
    ]


def current_phase(ad1_completed: int, ad1_total: int, running: list[str]) -> str:
    if ad1_total and ad1_completed < ad1_total:
        run = f"; running: {', '.join(running)}" if running else ""
        return f"PatchCore AD1 baseline benchmark on local CPU ({ad1_completed}/{ad1_total} categories{run})"
    if ad1_total and ad1_completed >= ad1_total:
        return "AD1 baseline complete; AD2 / QARS phases pending approval"
    return "Baseline preparation"
