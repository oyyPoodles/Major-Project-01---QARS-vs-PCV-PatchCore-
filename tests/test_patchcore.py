"""PatchCore wrapper tests with a small, randomly initialised backbone (no downloads)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("anomalib")

from src.models.patchcore import PatchCore, PatchCoreConfig  # noqa: E402

SMALL = dict(backbone="resnet18", layers=("layer2", "layer3"), pre_trained=False, num_neighbors=3)


def make(device="cpu", **kw):
    torch.manual_seed(0)
    return PatchCore(PatchCoreConfig(**{**SMALL, **kw}), device)


def batches(x, bs=4):
    return lambda: (x[i:i + bs] for i in range(0, len(x), bs))


@pytest.fixture(scope="module")
def train_x():
    g = torch.Generator().manual_seed(0)
    return torch.randn(6, 3, 64, 64, generator=g)


def test_init_and_feature_extraction():
    pc = make()
    emb, (h, w) = pc.embed(torch.randn(2, 3, 64, 64))
    assert (h, w) == (8, 8)                         # layer2 stride 8
    assert emb.shape == (2, 64, 128 + 256)          # resnet18 layer2 + layer3 channels
    assert pc.feature_grid(64, 64) == (8, 8)
    assert pc.feature_grid(64, 96) == (8, 12)


def test_memory_bank_all_patches(train_x):
    pc = make(coreset_sampling_ratio=0.1)
    rep = pc.fit(batches(train_x), [(64, 64)] * 6, seed=1)
    assert rep.n_patches_total == rep.n_candidates == 6 * 64
    assert rep.memory_bank_size == int(6 * 64 * 0.1) == pc.memory_bank_size
    assert rep.patches_per_unit_kept is None and rep.feature_dim == 384


def test_memory_bank_candidate_cap(train_x):
    pc = make(coreset_sampling_ratio=0.5, max_candidate_patches=120)
    rep = pc.fit(batches(train_x), [(64, 64)] * 6, seed=1)
    assert rep.patches_per_unit_kept == 20 and rep.n_candidates == 120
    assert rep.memory_bank_size == 60


def test_memory_bank_deterministic(train_x):
    banks = []
    for _ in range(2):
        pc = make(coreset_sampling_ratio=0.2, max_candidate_patches=200)
        torch.manual_seed(5)
        np.random.seed(5)
        pc.fit(batches(train_x), [(64, 64)] * 6, seed=3)
        banks.append(pc.model.memory_bank.clone())
    assert torch.equal(banks[0], banks[1])


def test_unit_stream_mismatch_raises(train_x):
    pc = make()
    with pytest.raises(RuntimeError):
        pc.fit(batches(train_x), [(64, 64)] * 5, seed=0)


def test_predict_shapes_and_train_image_scores_zero(train_x):
    pc = make(coreset_sampling_ratio=1.0)          # memory bank = every training patch
    pc.fit(batches(train_x), [(64, 64)] * 6)
    scores, maps = pc.predict(train_x[:2])
    assert scores.shape == (2,) and maps.shape == (2, 64, 64)
    assert np.all(np.abs(scores) < 1e-2) and np.abs(maps).max() < 1e-2
    noisy, _ = pc.predict(train_x[:2] + 3 * torch.randn(2, 3, 64, 64))
    assert np.all(noisy > scores)


def test_save_load_roundtrip(tmp_path, train_x):
    pc = make(coreset_sampling_ratio=0.3)
    pc.fit(batches(train_x), [(64, 64)] * 6)
    pc.save(tmp_path / "bank.pt")
    s1, m1 = pc.predict(train_x[:1])
    torch.manual_seed(0)                            # same random backbone weights
    pc2 = PatchCore.load(tmp_path / "bank.pt")
    s2, m2 = pc2.predict(train_x[:1])
    assert torch.equal(pc.model.memory_bank, pc2.model.memory_bank)
    np.testing.assert_allclose(s1, s2, rtol=1e-5)
    np.testing.assert_allclose(m1, m2, rtol=1e-5, atol=1e-6)


def test_cpu_execution(train_x):
    pc = make(device="cpu", coreset_sampling_ratio=0.2)
    pc.fit(batches(train_x), [(64, 64)] * 6)
    assert pc.model.memory_bank.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_execution(train_x):
    pc = make(device="cuda", coreset_sampling_ratio=0.2)
    pc.fit(batches(train_x), [(64, 64)] * 6)
    assert pc.model.memory_bank.device.type == "cuda"
    rep = pc.fit(batches(train_x), [(64, 64)] * 6)
    assert rep.extra["coreset_device"] == "cuda"              # coreset selection ran on the GPU
    scores, maps = pc.predict(train_x[:2])
    assert scores.shape == (2,) and np.isfinite(maps).all()


def test_coreset_reports_device(train_x):
    pc = make(coreset_sampling_ratio=0.2)
    rep = pc.fit(batches(train_x), [(64, 64)] * 6)
    assert rep.extra["coreset_device"] == "cpu"
