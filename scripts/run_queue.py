"""Run benchmark jobs strictly one after another, each behind the same safety gate.

Each job is one (experiment config, category) pair, launched exactly as a manual run:
    scripts/ram_watchdog.py <log>_resources.csv 800 -- python scripts/run_patchcore.py
        --experiment <cfg> --runtime configs/runtime/cpu_local.yaml --categories <cat> --no-progress
This file adds no model, data or metric settings. Before every job it checks:
  * the category has no COMPLETE.json yet (completed results are never touched);
  * no other run_patchcore.py process is running;
  * mains power is connected;
  * at least MIN_FREE_MB of RAM is available (waits up to WAIT_S for it, then stops).
The queue stops at the first failed gate or failed job; it never skips a failure silently.
Every decision is appended to results/logs/queue.jsonl.

usage: python scripts/run_queue.py <cfg.yaml>:<category> [<cfg.yaml>:<category> ...]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe") if os.name == "nt" else sys.executable
RUNTIME = "configs/runtime/cpu_local.yaml"
MIN_FREE_MB, WATCHDOG_FLOOR_MB, WAIT_S = 5000, 800, 1800
LOGS = ROOT / "results" / "logs"


def note(**kw) -> None:
    kw = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}
    print(json.dumps(kw), flush=True)
    with open(LOGS / "queue.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(kw) + "\n")


def other_runs() -> list[int]:
    me = os.getpid()
    return [p.pid for p in psutil.process_iter(["cmdline"]) if p.pid != me and p.info["cmdline"]
            and any(a.replace("\\", "/").endswith("scripts/run_patchcore.py") for a in p.info["cmdline"])]


def gate(job: str) -> bool:
    t0 = time.time()
    while True:
        avail = psutil.virtual_memory().available / 2**20
        batt = psutil.sensors_battery()
        plugged = batt is None or batt.power_plugged
        runs = other_runs()
        if avail >= MIN_FREE_MB and plugged and not runs:
            note(job=job, event="gate_pass", avail_mb=round(avail), disk_free_gb=round(psutil.disk_usage(str(ROOT)).free / 2**30, 1))
            return True
        if time.time() - t0 > WAIT_S:
            note(job=job, event="gate_fail", avail_mb=round(avail), plugged=plugged, other_runs=runs)
            return False
        time.sleep(60)


def main(jobs: list[str]) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        cfg_path, cat = job.rsplit(":", 1)
        cfg = yaml.safe_load((ROOT / cfg_path).read_text())
        exp, bench = cfg["experiment"]["name"], cfg["benchmark"]
        if (ROOT / "results" / "patchcore" / exp / bench / cat / "COMPLETE.json").exists():
            note(job=job, event="already_complete")
            continue
        if not gate(job):
            return 2
        stem = f"ad1_{cat}" if bench == "mvtec_ad1" else f"{exp}_{cat}"
        cmd = [PY, "scripts/ram_watchdog.py", str(LOGS / f"{stem}_resources.csv"), str(WATCHDOG_FLOOR_MB), "--",
               PY, "scripts/run_patchcore.py", "--experiment", cfg_path, "--runtime", RUNTIME,
               "--categories", cat, "--no-progress"]
        note(job=job, event="start", log=f"results/logs/{stem}.log")
        t = time.time()
        with open(LOGS / f"{stem}.log", "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        done = (ROOT / "results" / "patchcore" / exp / bench / cat / "COMPLETE.json").exists()
        note(job=job, event="finished", exit_code=rc, complete_marker=done, seconds=round(time.time() - t))
        if rc != 0 or not done:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
