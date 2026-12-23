import pytest
import yaml

from src.data.dataset_registry import DatasetRegistry


@pytest.fixture
def registry(both_root):
    return DatasetRegistry(both_root, {"mvtec_ad1": ["widget"], "mvtec_ad2": ["gizmo", "absent"]})


def test_manifest_verification(registry):
    rep = registry.verify_manifest()
    assert rep.root_exists
    assert rep.missing == {"mvtec_ad1": [], "mvtec_ad2": ["absent"]}
    assert rep.unclaimed_dirs == ["empty_dir"]
    assert rep.ambiguous_dirs == []
    assert not rep.ok


def test_select_specs(registry):
    assert registry.select(["mvtec_ad1"]) == [("mvtec_ad1", "widget")]
    assert registry.select(["mvtec_ad2/gizmo", "mvtec_ad2/gizmo"]) == [("mvtec_ad2", "gizmo")]
    assert registry.select(None)[0] == ("mvtec_ad1", "widget")
    with pytest.raises(KeyError):
        registry.select(["mvtec_ad1/gizmo"])          # wrong benchmark for category
    with pytest.raises(KeyError):
        registry.select(["mvtec_ad3"])


def test_load_uses_correct_adapter(registry):
    idx = registry.load("mvtec_ad2", "gizmo")
    assert idx.benchmark == "mvtec_ad2" and "test_public" in idx.splits


def test_unknown_benchmark_rejected(both_root):
    with pytest.raises(ValueError):
        DatasetRegistry(both_root, {"foo": []})


def test_from_config_root_precedence(tmp_path, both_root, monkeypatch):
    cfg_dir = tmp_path / "proj" / "configs"
    cfg_dir.mkdir(parents=True)
    cfg = cfg_dir / "dataset.yaml"
    cfg.write_text(yaml.safe_dump({"dataset_root": "Dataset",
                                   "benchmarks": {"mvtec_ad1": {"categories": ["widget"]}}}))
    monkeypatch.delenv("QARS_DATASET_ROOT", raising=False)
    assert DatasetRegistry.from_config(cfg).root == (tmp_path / "proj" / "Dataset").resolve()
    monkeypatch.setenv("QARS_DATASET_ROOT", str(both_root))
    assert DatasetRegistry.from_config(cfg).root == both_root
    assert DatasetRegistry.from_config(cfg, root=tmp_path).root == tmp_path
