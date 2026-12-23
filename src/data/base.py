"""Shared, benchmark-agnostic data structures for dataset adapters.

Every benchmark adapter (MVTec AD 1, MVTec AD 2, ...) produces the same
record types so downstream code has one consistent interface, while the
benchmark-specific *parsing protocol* stays inside each adapter.

Label semantics (never conflated):
    label = 0     -> verified normal sample
    label = 1     -> verified anomalous sample
    label = None  -> label NOT available locally (e.g. MVTec AD 2 private test
                     sets). Such samples must never be treated as normal.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional

IMAGE_EXTENSIONS = (".png",)


class MaskStatus(str, Enum):
    """Availability of a pixel-level ground-truth mask for a sample."""

    PRESENT = "present"                # anomalous sample, mask file found
    MISSING = "missing"                # anomalous sample, expected mask NOT found
    NOT_APPLICABLE = "not_applicable"  # normal sample: no mask by protocol (all-zero)
    WITHHELD = "withheld"              # label/mask not distributed (private test set)


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class SampleRecord:
    """One image of a benchmark, with all locally available annotations."""

    benchmark: str
    category: str
    split: str
    image_path: Path
    filename: str                     # original filename, preserved verbatim
    sample_id: Optional[str]          # numeric id parsed from filename, e.g. "007"
    label: Optional[int]              # 0 normal / 1 anomalous / None unknown
    defect_type: Optional[str]        # "good", defect class, "bad", or None if unknown
    mask_path: Optional[Path]
    mask_status: MaskStatus
    condition: Optional[str] = None   # acquisition condition (AD 2 lighting); None for AD 1

    @property
    def is_labeled(self) -> bool:
        return self.label is not None


@dataclass(frozen=True)
class Issue:
    """A structural problem found while indexing (missing mask, stray file, ...)."""

    benchmark: str
    category: str
    severity: Severity
    kind: str
    path: Optional[Path]
    message: str


@dataclass
class CategoryIndex:
    """All records and indexing issues of one category of one benchmark."""

    benchmark: str
    category: str
    root: Path
    records: list[SampleRecord] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    def by_split(self, split: str) -> list[SampleRecord]:
        return [r for r in self.records if r.split == split]

    def labeled(self) -> list[SampleRecord]:
        return [r for r in self.records if r.label is not None]

    @property
    def splits(self) -> list[str]:
        return sorted({r.split for r in self.records})

    def split_counts(self) -> dict[str, int]:
        return dict(Counter(r.split for r in self.records))


class BenchmarkAdapter(ABC):
    """Base class for one benchmark's directory protocol.

    Subclasses implement only parsing. They never modify, move or copy files.
    """

    #: unique benchmark identifier, e.g. "mvtec_ad1"
    name: str = ""
    #: splits defined by the benchmark protocol, in canonical order
    splits: tuple[str, ...] = ()
    #: splits whose labels are publicly available
    labeled_splits: tuple[str, ...] = ()

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    # ------------------------------------------------------------------ API
    @classmethod
    @abstractmethod
    def is_category_dir(cls, path: Path) -> bool:
        """Return True if *path* looks like a category folder of this benchmark."""

    def discover_categories(self) -> list[str]:
        """List category folders under the root that match this benchmark's layout."""
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and self.is_category_dir(p))

    @abstractmethod
    def index_category(self, category: str) -> CategoryIndex:
        """Parse one category into records + issues (no image decoding)."""

    # -------------------------------------------------------------- helpers
    def _issue(
        self,
        category: str,
        severity: Severity,
        kind: str,
        path: Optional[Path],
        message: str,
    ) -> Issue:
        return Issue(self.name, category, severity, kind, path, message)

    @staticmethod
    def _list_images(directory: Path) -> list[Path]:
        return sorted(
            p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    def _report_unexpected(
        self,
        index: CategoryIndex,
        directory: Path,
        allowed_dirs: Iterable[str] = (),
        allowed_files: Iterable[str] = (),
        allow_images: bool = False,
    ) -> None:
        """Record entries in *directory* that the protocol does not expect."""
        allowed_dirs = set(allowed_dirs)
        allowed_files = {f.lower() for f in allowed_files}
        for entry in sorted(directory.iterdir()):
            if entry.is_dir():
                if entry.name not in allowed_dirs:
                    index.issues.append(
                        self._issue(index.category, Severity.WARNING, "unexpected_directory",
                                    entry, f"Directory not part of the {self.name} protocol; ignored.")
                    )
            elif entry.name.lower() in allowed_files:
                continue
            elif allow_images and entry.suffix.lower() in IMAGE_EXTENSIONS:
                continue
            else:
                index.issues.append(
                    self._issue(index.category, Severity.WARNING, "unexpected_file",
                                entry, "File not part of the protocol; ignored.")
                )
