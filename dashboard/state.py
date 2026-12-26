"""Cached, read-only data access for the pages.

Cache keys include a file signature (mtime + size of every relevant file), so a newly completed
category invalidates the cache the next time any page renders; nothing waits for a TTL.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from dashboard import config
from dashboard.services import dataset_reader, experiment_reader as er, project_status, resource_reader as rr
from dashboard.services.data_loader import file_signature, read_csv, read_json, read_yaml

SESSION_EXPERIMENT = "q_experiment"


# ------------------------------------------------------------------ processes (short TTL)
@st.cache_data(ttl=5, show_spinner=False)
def _processes() -> list[dict]:
    return [p.__dict__ for p in rr.find_experiment_processes()]


def processes() -> list[rr.ExperimentProcess]:
    return [rr.ExperimentProcess(**d) for d in _processes()]


# ------------------------------------------------------------------ experiments
def experiments() -> list[er.ExperimentInfo]:
    return er.list_experiments()


def selected_experiment() -> Optional[er.ExperimentInfo]:
    exps = experiments()
    if not exps:
        return None
    name = st.session_state.get(SESSION_EXPERIMENT, config.DEFAULT_AD1_EXPERIMENT)
    for e in exps:
        if e.name == name:
            return e
    return exps[0]


@st.cache_data(show_spinner=False, max_entries=16)
def _load_experiment(exp_path: str, benchmark: str, categories: tuple, running: tuple, signature: tuple):
    d = er.load_experiment(Path(exp_path), benchmark, list(categories), running)
    return d


def experiment_data(info: er.ExperimentInfo, benchmark: Optional[str] = None) -> er.ExperimentData:
    bench = benchmark or (info.benchmarks[0] if info.benchmarks else config.AD1_BENCHMARK)
    manifest = config.benchmark_categories(bench)
    running = tuple(rr.running_categories(processes(), info.name, manifest))
    sig = er.experiment_signature(info.path, bench)
    return _load_experiment(str(info.path), bench, tuple(manifest), running, sig)


def ad1_data() -> Optional[er.ExperimentData]:
    """The AD1 experiment currently selected (or the default AD1 baseline)."""
    sel = selected_experiment()
    if sel and config.AD1_BENCHMARK in sel.benchmarks:
        return experiment_data(sel, config.AD1_BENCHMARK)
    for e in experiments():
        if config.AD1_BENCHMARK in e.benchmarks:
            return experiment_data(e, config.AD1_BENCHMARK)
    return None


def all_benchmark_data(benchmark: str) -> list[er.ExperimentData]:
    return [experiment_data(e, benchmark) for e in experiments() if benchmark in e.benchmarks]


@st.cache_data(show_spinner=False, max_entries=64)
def _category_files(result_dir: str, signature: tuple) -> dict:
    return er.category_files(result_dir)


def _str_or_none(x) -> Optional[str]:
    return x if isinstance(x, str) and x else None


def category_files(result_dir: Optional[str]) -> dict:
    result_dir = _str_or_none(result_dir)
    if not result_dir:
        return er.category_files(None)
    d = Path(result_dir)
    sig = file_signature([d / "COMPLETE.json", d / "metrics.json", d / "metadata.json", d / "per_image.csv"])
    return _category_files(result_dir, sig)


# ------------------------------------------------------------------ dataset (static, long TTL)
@st.cache_data(ttl=3600, show_spinner="Indexing dataset (read-only)…")
def dataset_table() -> tuple[pd.DataFrame, list[str]]:
    return dataset_reader.dataset_table()


@st.cache_data(ttl=3600, show_spinner=False, max_entries=32)
def category_records(benchmark: str, category: str) -> pd.DataFrame:
    return dataset_reader.category_records(benchmark, category)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=512)
def thumbnail(path: str, max_side: int = 320):
    return dataset_reader.thumbnail(path, max_side)


# ------------------------------------------------------------------ project status
@st.cache_data(ttl=60, show_spinner=False)
def module_status() -> list[dict]:
    return [m.__dict__ for m in project_status.all_module_status()]


@st.cache_data(ttl=60, show_spinner=False)
def experiment_config(name: str) -> tuple[Optional[dict], Optional[str]]:
    return read_yaml(config.CONFIGS_DIR / "experiments" / f"{name}.yaml")


@st.cache_data(ttl=60, show_spinner=False)
def yaml_file(rel: str):
    return read_yaml(config.PROJECT_ROOT / rel)


@st.cache_data(show_spinner=False, max_entries=64)
def _watchdog(path: str, signature: tuple):
    return rr.parse_watchdog_csv(path)


def watchdog_log(path: Optional[str]):
    path = _str_or_none(path)
    if not path:
        return None, {"error": "no resource log for this run"}
    return _watchdog(path, file_signature([Path(path)]))


def mark_refreshed() -> None:
    st.session_state["q_last_refresh"] = time.time()


def last_refresh() -> str:
    t = st.session_state.get("q_last_refresh") or time.time()
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
