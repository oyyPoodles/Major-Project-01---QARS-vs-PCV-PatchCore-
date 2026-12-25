"""Background CPU / RAM sampler (psutil) with named phases.

    mon = ResourceMonitor(interval=0.5).start()
    with mon.phase("fit"):
        ...
    mon.stop(); mon.summary()   # per phase: wall time, process RSS peak/mean, CPU %, system RAM

CPU % is the process's share of ALL logical CPUs (100 % = every logical core busy).
RSS is sampled; the OS peak (process_peak_rss_mb, peak working set) is also reported,
because a short spike between two samples can be missed.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Optional

from src.utils.profiling import process_peak_rss_mb


class ResourceMonitor:
    def __init__(self, interval: float = 0.5) -> None:
        import psutil

        self.interval = float(interval)
        self._proc = psutil.Process()
        self._psutil = psutil
        self._n_cpu = psutil.cpu_count(logical=True) or 1
        self._samples: list[tuple[float, float, float, float, float, Optional[str]]] = []
        self._phase: Optional[str] = None
        self._phases: dict[str, list[float]] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ control
    def start(self) -> "ResourceMonitor":
        self._proc.cpu_percent(None)              # prime the counters
        self._psutil.cpu_percent(None)
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    @contextmanager
    def phase(self, name: str):
        prev, self._phase = self._phase, name
        t0 = time.perf_counter()
        try:
            yield self
        finally:
            self._phases.setdefault(name, []).append(time.perf_counter() - t0)
            self._phase = prev

    def begin(self, name: str) -> None:
        """Start a phase (non-context-manager form)."""
        self.end()
        self._phase, self._phase_t0 = name, time.perf_counter()

    def end(self) -> None:
        if self._phase is not None and getattr(self, "_phase_t0", None) is not None:
            self._phases.setdefault(self._phase, []).append(time.perf_counter() - self._phase_t0)
        self._phase, self._phase_t0 = None, None

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                vm = self._psutil.virtual_memory()
                self._samples.append((
                    time.perf_counter(),
                    self._proc.memory_info().rss / 2 ** 20,
                    self._proc.cpu_percent(None) / self._n_cpu,
                    self._psutil.cpu_percent(None),
                    vm.available / 2 ** 20,
                    self._phase,
                ))
            except Exception:  # noqa: BLE001 - monitoring must never break a run
                pass

    # ------------------------------------------------------------ report
    @staticmethod
    def _stats(rows) -> dict:
        if not rows:
            return {"n_samples": 0}
        rss = [r[1] for r in rows]
        cpu = [r[2] for r in rows]
        sys_cpu = [r[3] for r in rows]
        avail = [r[4] for r in rows]
        return {
            "n_samples": len(rows),
            "rss_peak_mb": max(rss), "rss_mean_mb": sum(rss) / len(rss),
            "process_cpu_mean_pct": sum(cpu) / len(cpu), "process_cpu_max_pct": max(cpu),
            "system_cpu_mean_pct": sum(sys_cpu) / len(sys_cpu),
            "system_ram_available_min_mb": min(avail),
        }

    def summary(self) -> dict:
        vm = self._psutil.virtual_memory()
        out = {
            "interval_s": self.interval, "logical_cpus": self._n_cpu,
            "physical_cpus": self._psutil.cpu_count(logical=False),
            "system_ram_total_mb": vm.total / 2 ** 20,
            "process_peak_rss_os_mb": process_peak_rss_mb(),
            "overall": self._stats(self._samples), "phases": {},
        }
        for name, durations in self._phases.items():
            out["phases"][name] = {"wall_s": sum(durations),
                                   **self._stats([r for r in self._samples if r[5] == name])}
        return out
