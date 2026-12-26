"""Live machine statistics (psutil) and historical resource logs. Strictly observational:
nothing here launches, signals or stops any process.

Live values describe the machine *now*. Historical values (watchdog CSVs, metadata.json
`resources`) describe a past run. The two are kept in separate structures on purpose.
"""

from __future__ import annotations

import shlex
import time
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Optional

import pandas as pd

from dashboard import config
from dashboard.services.data_loader import read_csv, read_yaml

WATCHDOG_COLUMNS = ("t_s", "avail_mb", "swap_used_mb", "sys_cpu_pct", "child_rss_mb")
RUNNER_SCRIPT = "run_patchcore.py"
WATCHDOG_SCRIPT = "ram_watchdog.py"


# ------------------------------------------------------------------ historical (watchdog CSV)
def parse_watchdog_csv(path: Path | str, gap_s: float = config.SAMPLE_GAP_S) -> tuple[Optional[pd.DataFrame], dict]:
    """Parse a watchdog resource log; also report sampling gaps (machine suspended / asleep)."""
    df, err = read_csv(path, required=WATCHDOG_COLUMNS)
    summary: dict = {"error": err, "n_samples": 0, "gaps": [], "total_gap_s": 0.0}
    if df is None:
        return None, summary
    df = df[list(WATCHDOG_COLUMNS)].apply(pd.to_numeric, errors="coerce").dropna(subset=["t_s"])
    df = df.sort_values("t_s").reset_index(drop=True)
    if df.empty:
        summary["error"] = "no valid samples"
        return None, summary
    dt = df["t_s"].diff()
    gaps = [(float(df["t_s"].iloc[i - 1]), float(df["t_s"].iloc[i]), float(dt.iloc[i]))
            for i in dt.index[dt > gap_s]]
    summary.update({
        "n_samples": int(len(df)),
        "duration_s": float(df["t_s"].iloc[-1] - df["t_s"].iloc[0]),
        "min_avail_mb": float(df["avail_mb"].min()),
        "max_swap_used_mb": float(df["swap_used_mb"].max()),
        "peak_child_rss_mb": float(df["child_rss_mb"].max()),
        "mean_sys_cpu_pct": float(df["sys_cpu_pct"].mean()),
        "gaps": gaps,
        "total_gap_s": float(sum(g[2] for g in gaps)),
    })
    return df, summary


def metadata_resources(meta: dict) -> pd.DataFrame:
    """Per-phase resource summary recorded by the runner's ResourceMonitor."""
    phases = (meta or {}).get("resources", {}).get("phases", {}) or {}
    rows = [{"phase": k, **{kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))}}
            for k, v in phases.items() if isinstance(v, dict)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ live machine
def live_snapshot(disk_path: Path = config.PROJECT_ROOT) -> dict:
    import psutil

    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    try:
        disk = psutil.disk_usage(str(disk_path.anchor or disk_path))
        disk_d = {"disk_total_gb": disk.total / 2**30, "disk_used_gb": disk.used / 2**30,
                  "disk_free_gb": disk.free / 2**30, "disk_pct": disk.percent}
    except OSError:
        disk_d = {}
    me = psutil.Process()
    me.cpu_percent(interval=None)                      # prime the per-process counter
    sys_cpu = psutil.cpu_percent(interval=0.25)        # short blocking sample: never a spurious 0
    my_cpu = me.cpu_percent(interval=None) / max(psutil.cpu_count() or 1, 1)
    my_rss = me.memory_info().rss / 2**20
    return {
        "time": time.time(),
        "cpu_pct": sys_cpu,
        "cpu_logical": psutil.cpu_count(), "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_mb": vm.total / 2**20, "ram_used_mb": (vm.total - vm.available) / 2**20,
        "ram_available_mb": vm.available / 2**20, "ram_pct": vm.percent,
        "swap_used_mb": sw.used / 2**20,
        "dashboard_rss_mb": my_rss, "dashboard_cpu_pct": my_cpu,
        **disk_d,
    }


@dataclass
class ExperimentProcess:
    pid: int
    kind: str                 # "runner" | "watchdog"
    experiment_config: Optional[str]
    experiment_name: Optional[str]
    categories: list[str]
    debug: bool
    started: float
    elapsed_s: float
    rss_mb: float
    cpu_pct: Optional[float]
    cmdline: str


def parse_runner_args(argv: list[str]) -> dict:
    """Extract --experiment / --categories / --max-images from a run_patchcore.py command line."""
    out = {"experiment": None, "categories": [], "debug": False}
    try:
        i = next(k for k, a in enumerate(argv) if a.replace("\\", "/").endswith(RUNNER_SCRIPT))
    except StopIteration:
        return out
    args = argv[i + 1:]
    k = 0
    while k < len(args):
        a = args[k]
        if a == "--experiment" and k + 1 < len(args):
            out["experiment"] = args[k + 1]; k += 2; continue
        if a.startswith("--experiment="):
            out["experiment"] = a.split("=", 1)[1]
        elif a == "--categories":
            k += 1
            while k < len(args) and not args[k].startswith("--"):
                out["categories"].append(args[k]); k += 1
            continue
        elif a.startswith("--max-images"):
            out["debug"] = True
        k += 1
    return out


def experiment_name_from_config(cfg_path: Optional[str]) -> Optional[str]:
    if not cfg_path:
        return None
    p = Path(cfg_path)
    if not p.is_absolute():
        p = config.PROJECT_ROOT / p
    try:
        cfg, _ = read_yaml(p)
    except PermissionError:
        cfg = None
    name = ((cfg or {}).get("experiment") or {}).get("name") if isinstance(cfg, dict) else None
    return name or p.stem


def find_experiment_processes() -> list[ExperimentProcess]:
    """Live run_patchcore.py runners and RAM watchdogs (de-duplicated venv launcher pairs)."""
    import psutil

    now = time.time()
    found: dict[tuple, ExperimentProcess] = {}
    for p in psutil.process_iter(["pid", "cmdline", "create_time", "memory_info"]):
        try:
            argv = p.info["cmdline"] or []
            if not argv:
                continue
            joined = " ".join(argv)
            is_py_script = any(a.replace("\\", "/").endswith(RUNNER_SCRIPT) for a in argv)
            is_watchdog = any(a.replace("\\", "/").endswith(WATCHDOG_SCRIPT) for a in argv)
            if not (is_py_script or is_watchdog) or "-c" in argv[:2]:
                continue
            kind = "watchdog" if is_watchdog else "runner"
            parsed = parse_runner_args(argv)
            key = (kind, tuple(argv[1:]))
            rss = (p.info["memory_info"].rss / 2**20) if p.info["memory_info"] else 0.0
            ep = ExperimentProcess(
                pid=p.info["pid"], kind=kind, experiment_config=parsed["experiment"],
                experiment_name=experiment_name_from_config(parsed["experiment"]),
                categories=parsed["categories"], debug=parsed["debug"],
                started=p.info["create_time"], elapsed_s=now - p.info["create_time"],
                rss_mb=rss, cpu_pct=None, cmdline=joined)
            prev = found.get(key)
            # A Windows venv launcher and its child share argv[1:]; keep the oldest pid, the
            # largest RSS (the real worker) -> report both facts on one row.
            if prev is None:
                found[key] = ep
            else:
                prev.rss_mb = max(prev.rss_mb, ep.rss_mb)
                if ep.started < prev.started:
                    prev.pid, prev.started, prev.elapsed_s = ep.pid, ep.started, ep.elapsed_s
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return sorted(found.values(), key=lambda e: e.started)


def running_categories(processes: list[ExperimentProcess], experiment_name: str,
                       manifest: list[str]) -> list[str]:
    out: list[str] = []
    for pr in processes:
        if pr.kind != "runner" or pr.debug or pr.experiment_name != experiment_name:
            continue
        cats = pr.categories
        if not cats or cats in (["all"],):
            cats = manifest
        out += [c for c in cats if c not in out]
    return out


def torch_build_info() -> dict:
    """Installed torch build, read from package metadata (does not import torch / touch CUDA)."""
    import importlib.util
    import re

    try:
        v = importlib_metadata.version("torch")
    except importlib_metadata.PackageNotFoundError:
        return {"torch_version": None, "cuda_build": None, "cuda_version": None, "note": "torch not installed"}
    cuda_ver, cuda_build = None, None
    spec = importlib.util.find_spec("torch")          # locates the package without importing it
    if spec and spec.origin:
        vfile = Path(spec.origin).parent / "version.py"
        try:
            m = re.search(r"^cuda\s*[:=].*?=?\s*(None|'[^']*'|\"[^\"]*\")\s*$",
                          vfile.read_text(encoding="utf-8"), re.M)
            if m:
                raw = m.group(1).strip("'\"")
                cuda_build = raw != "None"
                cuda_ver = None if raw == "None" else raw
        except OSError:
            pass
    if cuda_build is None and "+cpu" in v:
        cuda_build = False
    note = ("CPU-only torch build: CUDA cannot be initialised" if cuda_build is False else
            f"CUDA build ({cuda_ver})" if cuda_build else "could not determine the build")
    return {"torch_version": v, "cuda_build": cuda_build, "cuda_version": cuda_ver, "note": note}


def shell_join(argv: list[str]) -> str:
    try:
        return shlex.join(argv)
    except TypeError:
        return " ".join(map(str, argv))
