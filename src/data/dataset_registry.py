"""Unified, config-driven registry of benchmark adapters.

The registry keeps benchmarks strictly separate: every selection is a
``(benchmark, category)`` pair, and each pair is parsed only by its own
benchmark's adapter.

Selection specs accepted by :meth:`DatasetRegistry.select`::

    "mvtec_ad1"              all manifest categories of MVTec AD 1
    "mvtec_ad2/can"          a single category
    "mvtec_ad1/*"            same as "mvtec_ad1"
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import yaml

from .base import BenchmarkAdapter, CategoryIndex
from .mvtec_ad1 import MVTecAD1Adapter
from .mvtec_ad2 import MVTecAD2Adapter

ADAPTERS: dict[str, type[BenchmarkAdapter]] = {
    MVTecAD1Adapter.name: MVTecAD1Adapter,
    MVTecAD2Adapter.name: MVTecAD2Adapter,
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "dataset.yaml"
ENV_DATASET_ROOT = "QARS_DATASET_ROOT"


@dataclass
class ManifestReport:
    """Comparison of the configured category manifest with what is on disk."""

    root: Path
    root_exists: bool
    #: benchmark -> categories listed in config that are missing / not recognised on disk
    missing: dict[str, list[str]] = field(default_factory=dict)
    #: benchmark -> categories found on disk matching the layout but not in the manifest
    unlisted: dict[str, list[str]] = field(default_factory=dict)
    #: directories matching no benchmark layout
    unclaimed_dirs: list[str] = field(default_factory=list)
    #: directories matching more than one benchmark layout
    ambiguous_dirs: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (self.root_exists and not any(self.missing.values())
                and not self.ambiguous_dirs)

    def to_dict(self) -> dict:
        return {
            "root": str(self.root),
            "root_exists": self.root_exists,
            "ok": self.ok,
            "missing": self.missing,
            "unlisted": self.unlisted,
            "unclaimed_dirs": self.unclaimed_dirs,
            "ambiguous_dirs": self.ambiguous_dirs,
        }


class DatasetRegistry:
    def __init__(self, root: Path | str, manifest: dict[str, list[str]],
                 benchmark_meta: Optional[dict[str, dict]] = None) -> None:
        unknown = set(manifest) - set(ADAPTERS)
        if unknown:
            raise ValueError(f"No adapter registered for benchmark(s): {sorted(unknown)}")
        self.root = Path(root)
        self.manifest = {b: list(c) for b, c in manifest.items()}
        self.benchmark_meta = benchmark_meta or {}
        self._adapters = {b: ADAPTERS[b](self.root) for b in self.manifest}

    # --------------------------------------------------------- construction
    @classmethod
    def from_config(cls, config_path: Path | str = DEFAULT_CONFIG,
                    root: Path | str | None = None) -> "DatasetRegistry":
        """Build from ``configs/dataset.yaml``.

        Root precedence: explicit ``root`` > ``$QARS_DATASET_ROOT`` > config value.
        A relative config value is resolved against the project root.
        """
        config_path = Path(config_path)
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        resolved = root or os.environ.get(ENV_DATASET_ROOT) or cfg["dataset_root"]
        resolved = Path(resolved)
        if not resolved.is_absolute():
            resolved = (config_path.resolve().parent.parent / resolved).resolve()
        benchmarks = cfg["benchmarks"]
        manifest = {name: spec["categories"] for name, spec in benchmarks.items()}
        return cls(resolved, manifest, benchmark_meta=benchmarks)

    # ----------------------------------------------------------------- query
    @property
    def benchmarks(self) -> list[str]:
        return list(self.manifest)

    def adapter(self, benchmark: str) -> BenchmarkAdapter:
        try:
            return self._adapters[benchmark]
        except KeyError:
            raise KeyError(f"Unknown benchmark '{benchmark}'. Known: {self.benchmarks}") from None

    def categories(self, benchmark: str) -> list[str]:
        self.adapter(benchmark)
        return list(self.manifest[benchmark])

    def select(self, specs: Iterable[str] | None = None) -> list[tuple[str, str]]:
        """Resolve selection specs into an ordered, de-duplicated list of pairs."""
        specs = list(specs) if specs else self.benchmarks
        out: list[tuple[str, str]] = []
        for spec in specs:
            bench, _, cat = spec.partition("/")
            cats = self.categories(bench)
            if cat in ("", "*"):
                chosen = cats
            elif cat in cats:
                chosen = [cat]
            else:
                raise KeyError(f"Category '{cat}' is not in the {bench} manifest: {cats}")
            for c in chosen:
                if (bench, c) not in out:
                    out.append((bench, c))
        return out

    def load(self, benchmark: str, category: str) -> CategoryIndex:
        if category not in self.categories(benchmark):
            raise KeyError(f"Category '{category}' is not in the {benchmark} manifest.")
        return self.adapter(benchmark).index_category(category)

    def load_selection(self, specs: Iterable[str] | None = None) -> list[CategoryIndex]:
        return [self.load(b, c) for b, c in self.select(specs)]

    # ------------------------------------------------------------ validation
    def verify_manifest(self) -> ManifestReport:
        report = ManifestReport(root=self.root, root_exists=self.root.is_dir())
        if not report.root_exists:
            report.missing = {b: list(c) for b, c in self.manifest.items()}
            return report

        dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        matches = {d.name: [b for b, a in self._adapters.items() if a.is_category_dir(d)]
                   for d in dirs}
        for bench, cats in self.manifest.items():
            report.missing[bench] = [c for c in cats if bench not in matches.get(c, [])]
            report.unlisted[bench] = [d for d, bs in matches.items()
                                      if bench in bs and d not in cats]
        report.unclaimed_dirs = [d for d, bs in matches.items() if not bs]
        report.ambiguous_dirs = [d for d, bs in matches.items() if len(bs) > 1]
        return report
