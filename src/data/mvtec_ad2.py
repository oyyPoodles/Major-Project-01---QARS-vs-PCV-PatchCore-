"""MVTec AD 2 adapter (Heckler-Kram et al., arXiv:2503.21622, 2025).

Directory protocol, verified against the local copy (``can``, ``sheet_metal``)
and the official dataset description:

    <category>/
        train/good/NNN_regular.png                 normal, regular lighting only
        validation/good/NNN_regular.png            normal, regular lighting only
        test_public/good/NNN_<condition>.png       normal, labeled
        test_public/bad/NNN_<condition>.png        anomalous, labeled
        test_public/ground_truth/bad/NNN_<condition>_mask.png
        test_private/NNN_regular.png               UNLABELED (ground truth on eval server)
        test_private_mixed/NNN_mixed.png           UNLABELED, random seen/unseen lighting

``<condition>`` is the lighting condition: regular, overexposed, underexposed,
shift_1, shift_2, shift_3 (test_public) or mixed (test_private_mixed).

Private test images get ``label=None`` and ``MaskStatus.WITHHELD``. They are
never treated as normal, and no local metric may be computed on them.
"""

from __future__ import annotations

import re
from pathlib import Path

from .base import (
    BenchmarkAdapter,
    CategoryIndex,
    MaskStatus,
    SampleRecord,
    Severity,
)

KNOWN_CONDITIONS = (
    "regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "mixed",
)
_IMAGE_RE = re.compile(r"^(?P<id>\d+)_(?P<cond>.+)\.png$", re.IGNORECASE)

_NORMAL, _ANOMALOUS = "good", "bad"
TRAIN, VALIDATION = "train", "validation"
TEST_PUBLIC, TEST_PRIVATE, TEST_PRIVATE_MIXED = "test_public", "test_private", "test_private_mixed"


class MVTecAD2Adapter(BenchmarkAdapter):
    name = "mvtec_ad2"
    splits = (TRAIN, VALIDATION, TEST_PUBLIC, TEST_PRIVATE, TEST_PRIVATE_MIXED)
    labeled_splits = (TRAIN, VALIDATION, TEST_PUBLIC)
    unlabeled_splits = (TEST_PRIVATE, TEST_PRIVATE_MIXED)

    @classmethod
    def is_category_dir(cls, path: Path) -> bool:
        return (path / TRAIN).is_dir() and (path / TEST_PUBLIC).is_dir()

    @staticmethod
    def mask_path_for(category_dir: Path, image_name: str) -> Path:
        return category_dir / TEST_PUBLIC / "ground_truth" / _ANOMALOUS / f"{Path(image_name).stem}_mask.png"

    def index_category(self, category: str) -> CategoryIndex:
        cat_dir = self.root / category
        index = CategoryIndex(self.name, category, self.root)
        if not cat_dir.is_dir():
            index.issues.append(self._issue(category, Severity.ERROR, "missing_category", cat_dir,
                                            "Category directory does not exist."))
            return index

        self._report_unexpected(index, cat_dir, allowed_dirs=self.splits,
                                allowed_files=("license.txt", "readme.txt"))

        # ---- normal-only splits
        for split in (TRAIN, VALIDATION):
            split_dir = cat_dir / split
            if not split_dir.is_dir():
                index.issues.append(self._issue(category, Severity.ERROR, "missing_split", split_dir,
                                                f"{split}/ directory not found."))
                continue
            self._report_unexpected(index, split_dir, allowed_dirs=(_NORMAL,))
            good = split_dir / _NORMAL
            if not good.is_dir():
                index.issues.append(self._issue(category, Severity.ERROR, "missing_split", good,
                                                f"{split}/good/ not found."))
                continue
            self._report_unexpected(index, good, allow_images=True)
            for img in self._list_images(good):
                rec = self._record(index, split, img, 0, _NORMAL, None, MaskStatus.NOT_APPLICABLE)
                index.records.append(rec)
                if rec.condition not in (None, "regular"):
                    index.issues.append(self._issue(
                        category, Severity.WARNING, "unexpected_condition", img,
                        f"{split} is expected to contain regular lighting only."))

        # ---- labeled public test set
        pub = cat_dir / TEST_PUBLIC
        if pub.is_dir():
            self._index_test_public(index, cat_dir)
        else:
            index.issues.append(self._issue(category, Severity.ERROR, "missing_split", pub,
                                            "test_public/ directory not found."))

        # ---- unlabeled private test sets (flat folders)
        for split in self.unlabeled_splits:
            split_dir = cat_dir / split
            if not split_dir.is_dir():
                index.issues.append(self._issue(category, Severity.WARNING, "missing_split", split_dir,
                                                f"{split}/ directory not found."))
                continue
            self._report_unexpected(index, split_dir, allow_images=True)
            for img in self._list_images(split_dir):
                index.records.append(self._record(index, split, img, None, None, None,
                                                  MaskStatus.WITHHELD))
        return index

    def _index_test_public(self, index: CategoryIndex, cat_dir: Path) -> None:
        category = index.category
        pub = cat_dir / TEST_PUBLIC
        gt_bad = pub / "ground_truth" / _ANOMALOUS
        self._report_unexpected(index, pub, allowed_dirs=(_NORMAL, _ANOMALOUS, "ground_truth"))

        good = pub / _NORMAL
        if good.is_dir():
            self._report_unexpected(index, good, allow_images=True)
            for img in self._list_images(good):
                index.records.append(self._record(index, TEST_PUBLIC, img, 0, _NORMAL, None,
                                                  MaskStatus.NOT_APPLICABLE))
        else:
            index.issues.append(self._issue(category, Severity.ERROR, "missing_split", good,
                                            "test_public/good/ not found."))

        bad = pub / _ANOMALOUS
        bad_names: set[str] = set()
        if bad.is_dir():
            self._report_unexpected(index, bad, allow_images=True)
            for img in self._list_images(bad):
                bad_names.add(img.stem)
                mask = self.mask_path_for(cat_dir, img.name)
                if mask.is_file():
                    index.records.append(self._record(index, TEST_PUBLIC, img, 1, _ANOMALOUS, mask,
                                                      MaskStatus.PRESENT))
                else:
                    index.records.append(self._record(index, TEST_PUBLIC, img, 1, _ANOMALOUS, None,
                                                      MaskStatus.MISSING))
                    index.issues.append(self._issue(
                        category, Severity.ERROR, "missing_mask", mask,
                        f"Anomalous image {img.name} has no ground-truth mask."))
        else:
            index.issues.append(self._issue(category, Severity.ERROR, "missing_split", bad,
                                            "test_public/bad/ not found."))

        gt_root = pub / "ground_truth"
        if gt_root.is_dir():
            self._report_unexpected(index, gt_root, allowed_dirs=(_ANOMALOUS,))
        if gt_bad.is_dir():
            self._report_unexpected(index, gt_bad, allow_images=True)
            for m in self._list_images(gt_bad):
                stem = m.stem[:-5] if m.stem.endswith("_mask") else None
                if stem is None or stem not in bad_names:
                    index.issues.append(self._issue(category, Severity.WARNING, "orphan_mask", m,
                                                    "Mask has no corresponding test image."))
        elif bad_names:
            index.issues.append(self._issue(category, Severity.ERROR, "missing_ground_truth", gt_bad,
                                            "test_public/ground_truth/bad/ not found."))

    def _record(self, index: CategoryIndex, split: str, img: Path, label: int | None,
                defect: str | None, mask: Path | None, status: MaskStatus) -> SampleRecord:
        m = _IMAGE_RE.match(img.name)
        sample_id = condition = None
        if m is None:
            index.issues.append(self._issue(index.category, Severity.WARNING, "nonstandard_filename",
                                            img, "Filename does not match NNN_<condition>.png."))
        else:
            sample_id, condition = m.group("id"), m.group("cond").lower()
            if condition not in KNOWN_CONDITIONS:
                index.issues.append(self._issue(index.category, Severity.WARNING, "unknown_condition",
                                                img, f"Unknown lighting condition '{condition}'."))
        return SampleRecord(
            benchmark=self.name,
            category=index.category,
            split=split,
            image_path=img,
            filename=img.name,
            sample_id=sample_id,
            label=label,
            defect_type=defect,
            mask_path=mask,
            mask_status=status,
            condition=condition,
        )
