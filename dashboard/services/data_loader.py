"""Safe, read-only file readers. Every reader returns (value, error) and never raises on bad files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd
import yaml

from dashboard.config import safe_path


def read_json(path: Path | str) -> tuple[Optional[Any], Optional[str]]:
    try:
        p = safe_path(path)
        if not p.is_file():
            return None, f"missing: {p.name}"
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh), None
    except (OSError, ValueError, PermissionError) as exc:
        return None, f"{Path(path).name}: {exc.__class__.__name__}: {exc}"


def read_yaml(path: Path | str) -> tuple[Optional[Any], Optional[str]]:
    try:
        p = safe_path(path)
        if not p.is_file():
            return None, f"missing: {p.name}"
        with open(p, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh), None
    except (OSError, yaml.YAMLError, PermissionError) as exc:
        return None, f"{Path(path).name}: {exc.__class__.__name__}: {exc}"


def read_csv(path: Path | str, required: Iterable[str] = ()) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """Read a CSV; fail softly when missing, empty, unparsable or lacking required columns."""
    try:
        p = safe_path(path)
        if not p.is_file():
            return None, f"missing: {p.name}"
        if p.stat().st_size == 0:
            return None, f"empty file: {p.name}"
        df = pd.read_csv(p)
    except (OSError, ValueError, PermissionError, pd.errors.ParserError) as exc:
        return None, f"{Path(path).name}: {exc.__class__.__name__}: {exc}"
    missing = [c for c in required if c not in df.columns]
    if missing:
        return None, f"{Path(path).name}: missing columns {missing}"
    return df, None


def read_jsonl(path: Path | str) -> tuple[list[dict], list[str]]:
    """Read JSON lines; malformed lines are skipped and reported."""
    rows: list[dict] = []
    errors: list[str] = []
    try:
        p = safe_path(path)
        if not p.is_file():
            return rows, errors
        with open(p, "r", encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except ValueError:
                    errors.append(f"{p.name}: line {i} is not valid JSON")
    except (OSError, PermissionError) as exc:
        errors.append(f"{Path(path).name}: {exc}")
    return rows, errors


def read_text_tail(path: Path | str, max_lines: int = 200) -> tuple[Optional[str], Optional[str]]:
    """Last lines of a text log. tqdm carriage-return updates are collapsed to their final state."""
    try:
        p = safe_path(path)
        if not p.is_file():
            return None, f"missing: {p.name}"
        with open(p, "r", encoding="utf-8", errors="replace", newline="") as fh:
            raw = fh.read()
    except (OSError, PermissionError) as exc:
        return None, str(exc)
    lines = [ln.rstrip("\r").split("\r")[-1] for ln in raw.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines[-max_lines:]), None


def file_signature(paths: Iterable[Path]) -> tuple:
    """(name, mtime_ns, size) tuple used as a cache key: changes whenever any file changes."""
    sig = []
    for p in paths:
        try:
            st = Path(p).stat()
            sig.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append((str(p), None, None))
    return tuple(sig)


def get_nested(d: Any, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d
