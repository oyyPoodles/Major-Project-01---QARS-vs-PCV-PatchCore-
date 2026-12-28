"""The benchmark queue must never start a job that is unsafe or already complete."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_queue as rq  # noqa: E402


def _fake_env(monkeypatch, tmp_path, avail_mb, plugged=True, runs=()):
    monkeypatch.setattr(rq, "LOGS", tmp_path)
    monkeypatch.setattr(rq, "WAIT_S", 0)
    monkeypatch.setattr(rq.time, "sleep", lambda s: None)
    monkeypatch.setattr(rq.psutil, "virtual_memory", lambda: SimpleNamespace(available=avail_mb * 2**20))
    monkeypatch.setattr(rq.psutil, "sensors_battery", lambda: SimpleNamespace(power_plugged=plugged))
    monkeypatch.setattr(rq, "other_runs", lambda: list(runs))


def test_gate_requires_5gb_free_ram(monkeypatch, tmp_path):
    _fake_env(monkeypatch, tmp_path, avail_mb=4999)
    assert rq.gate("x") is False
    _fake_env(monkeypatch, tmp_path, avail_mb=5000)
    assert rq.gate("x") is True


def test_gate_refuses_battery_power_and_concurrent_runs(monkeypatch, tmp_path):
    _fake_env(monkeypatch, tmp_path, avail_mb=9000, plugged=False)
    assert rq.gate("x") is False
    _fake_env(monkeypatch, tmp_path, avail_mb=9000, runs=[123])
    assert rq.gate("x") is False


def test_completed_category_is_never_relaunched(monkeypatch, tmp_path):
    root = tmp_path / "proj"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "e.yaml").write_text("experiment: {name: e}\nbenchmark: mvtec_ad1\n")
    done = root / "results" / "patchcore" / "e" / "mvtec_ad1" / "bottle"
    done.mkdir(parents=True)
    (done / "COMPLETE.json").write_text("{}")
    monkeypatch.setattr(rq, "ROOT", root)
    _fake_env(monkeypatch, tmp_path, avail_mb=9000)
    launched = []
    monkeypatch.setattr(rq.subprocess, "call", lambda *a, **k: launched.append(a) or 0)
    assert rq.main(["configs/e.yaml:bottle"]) == 0
    assert launched == []


def test_queue_stops_at_first_failed_gate(monkeypatch, tmp_path):
    root = tmp_path / "proj"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "e.yaml").write_text("experiment: {name: e}\nbenchmark: mvtec_ad1\n")
    monkeypatch.setattr(rq, "ROOT", root)
    _fake_env(monkeypatch, tmp_path, avail_mb=1000)
    launched = []
    monkeypatch.setattr(rq.subprocess, "call", lambda *a, **k: launched.append(a) or 0)
    assert rq.main(["configs/e.yaml:a", "configs/e.yaml:b"]) == 2
    assert launched == []
