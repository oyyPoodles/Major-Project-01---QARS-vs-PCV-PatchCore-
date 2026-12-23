"""MVTec AD 1 adapter (Bergmann et al., CVPR 2019).

Directory protocol, verified against the local copy:

    <category>/
        train/good/NNN.png                    normal training images
        test/good/NNN.png                     normal test images (no mask by protocol)
        test/<defect_type>/NNN.png            anomalous test images
        ground_truth/<defect_type>/NNN_mask.png   binary mask for each anomalous test image
        license.txt, readme.txt

Normal test images have no mask file; their ground truth is an all-zero mask.
An anomalous image whose mask is not on disk is reported as MISSING (an error),
never silently treated as normal.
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

_IMAGE_RE = re.compile(r"^(?P<id>\d+)\.png$", re.IGNORECASE)
_NORMAL = "good"


class MVTecAD1Adapter(BenchmarkAdapter):
    name = "mvtec_ad1"
    splits = ("train", "test")
    labeled_splits = ("train", "test")

    @classmethod
    def is_category_dir(cls, path: Path) -> bool:
        return (path / "train").is_dir() and (path / "test").is_dir()

    @staticmethod
    def mask_path_for(gt_dir: Path, defect_type: str, image_name: str) -> Path:
        return gt_dir / defect_type / f"{Path(image_name).stem}_mask.png"

    def index_category(self, category: str) -> CategoryIndex:
        cat_dir = self.root / category
        index = CategoryIndex(self.name, category, self.root)
        if not cat_dir.is_dir():
            index.issues.append(self._issue(category, Severity.ERROR, "missing_category", cat_dir,
                                            "Category directory does not exist."))
            return index

        self._report_unexpected(index, cat_dir, allowed_dirs=("train", "test", "ground_truth"),
                                allowed_files=("license.txt", "readme.txt"))

        train_dir, test_dir, gt_dir = cat_dir / "train", cat_dir / "test", cat_dir / "ground_truth"

        # ---- train: only normal images are allowed
        if not train_dir.is_dir():
            index.issues.append(self._issue(category, Severity.ERROR, "missing_split", train_dir,
                                            "train/ directory not found."))
        else:
            self._report_unexpected(index, train_dir, allowed_dirs=(_NORMAL,))
            if (train_dir / _NORMAL).is_dir():
                self._report_unexpected(index, train_dir / _NORMAL, allow_images=True)
                for img in self._list_images(train_dir / _NORMAL):
                    index.records.append(self._record(index, "train", img, _NORMAL, None,
                                                      MaskStatus.NOT_APPLICABLE))
            else:
                index.issues.append(self._issue(category, Severity.ERROR, "missing_split",
                                                train_dir / _NORMAL, "train/good/ not found."))

        # ---- test: good + defect types
        test_types: set[str] = set()
        if not test_dir.is_dir():
            index.issues.append(self._issue(category, Severity.ERROR, "missing_split", test_dir,
                                            "test/ directory not found."))
        else:
            self._report_unexpected(index, test_dir,
                                    allowed_dirs=[d.name for d in test_dir.iterdir() if d.is_dir()])
            for type_dir in sorted(d for d in test_dir.iterdir() if d.is_dir()):
                defect = type_dir.name
                test_types.add(defect)
                self._report_unexpected(index, type_dir, allow_images=True)
                for img in self._list_images(type_dir):
                    if defect == _NORMAL:
                        index.records.append(self._record(index, "test", img, defect, None,
                                                          MaskStatus.NOT_APPLICABLE))
                        continue
                    mask = self.mask_path_for(gt_dir, defect, img.name)
                    if mask.is_file():
                        index.records.append(self._record(index, "test", img, defect, mask,
                                                          MaskStatus.PRESENT))
                    else:
                        index.records.append(self._record(index, "test", img, defect, None,
                                                          MaskStatus.MISSING))
                        index.issues.append(self._issue(
                            category, Severity.ERROR, "missing_mask", mask,
                            f"Anomalous image {img.name} ({defect}) has no ground-truth mask."))

        # ---- ground truth: orphan masks / unexpected folders
        if not gt_dir.is_dir():
            if any(t != _NORMAL for t in test_types):
                index.issues.append(self._issue(category, Severity.ERROR, "missing_ground_truth",
                                                gt_dir, "ground_truth/ directory not found."))
        else:
            for type_dir in sorted(d for d in gt_dir.iterdir() if d.is_dir()):
                if type_dir.name not in test_types or type_dir.name == _NORMAL:
                    index.issues.append(self._issue(
                        category, Severity.WARNING, "unexpected_directory", type_dir,
                        "Ground-truth folder has no matching anomalous test folder."))
                    continue
                for m in self._list_images(type_dir):
                    stem = m.stem[:-5] if m.stem.endswith("_mask") else None
                    if stem is None or not (test_dir / type_dir.name / f"{stem}.png").is_file():
                        index.issues.append(self._issue(
                            category, Severity.WARNING, "orphan_mask", m,
                            "Mask has no corresponding test image."))
            for f in sorted(p for p in gt_dir.rglob("*") if p.is_file()
                            and p.suffix.lower() not in (".png",)):
                index.issues.append(self._issue(category, Severity.WARNING, "unexpected_file", f,
                                                "File not part of the protocol; ignored."))
        return index

    def _record(self, index: CategoryIndex, split: str, img: Path, defect: str,
                mask: Path | None, status: MaskStatus) -> SampleRecord:
        m = _IMAGE_RE.match(img.name)
        if m is None:
            index.issues.append(self._issue(index.category, Severity.WARNING, "nonstandard_filename",
                                            img, "Filename does not match NNN.png."))
        return SampleRecord(
            benchmark=self.name,
            category=index.category,
            split=split,
            image_path=img,
            filename=img.name,
            sample_id=m.group("id") if m else None,
            label=0 if defect == _NORMAL else 1,
            defect_type=defect,
            mask_path=mask,
            mask_status=status,
            condition=None,
        )
