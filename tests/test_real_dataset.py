"""Integration checks on the real local dataset (skipped if Dataset/ is absent).

Expected counts are the published split sizes (MVTec AD 1 paper; MVTec AD 2
paper Table IV for `can`) and the locally verified layout.
"""

import pytest

from conftest import REAL_DATASET
from src.data.dataset_registry import DEFAULT_CONFIG, DatasetRegistry

pytestmark = pytest.mark.skipif(not REAL_DATASET.is_dir(), reason="real dataset not available")


@pytest.fixture(scope="module")
def registry():
    return DatasetRegistry.from_config(DEFAULT_CONFIG, root=REAL_DATASET)


def test_manifest_matches_disk(registry):
    rep = registry.verify_manifest()
    assert rep.ok, rep.to_dict()
    assert rep.unlisted == {"mvtec_ad1": [], "mvtec_ad2": []}
    assert rep.unclaimed_dirs == []
    assert len(registry.categories("mvtec_ad1")) == 15
    assert registry.categories("mvtec_ad2") == ["can", "sheet_metal"]


def test_ad1_totals(registry):
    idx = registry.load_selection(["mvtec_ad1"])
    recs = [r for i in idx for r in i.records]
    assert sum(r.split == "train" for r in recs) == 3629
    assert sum(r.split == "test" for r in recs) == 1725
    assert sum(r.label == 1 for r in recs) == 1258
    assert not any(i.issues for i in idx)


def test_ad2_can_counts(registry):
    idx = registry.load("mvtec_ad2", "can")
    assert idx.split_counts() == {"train": 412, "validation": 46, "test_public": 162,
                                  "test_private": 321, "test_private_mixed": 321}
    pub = idx.by_split("test_public")
    assert sum(r.label == 0 for r in pub) == 72 and sum(r.label == 1 for r in pub) == 90
    assert idx.issues == []
