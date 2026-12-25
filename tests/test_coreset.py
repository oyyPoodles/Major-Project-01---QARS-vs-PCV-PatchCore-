"""chunked_exact must select exactly the same coreset as Anomalib's KCenterGreedy."""

import numpy as np
import pytest
import torch

pytest.importorskip("anomalib")

from src.models.coreset import CORESET_IMPLS, ChunkedKCenterGreedy, select_coreset  # noqa: E402


def _run(impl, x, ratio, seed, **kw):
    # projection: torch global RNG + NumPy global RNG (sklearn, random_state=None); start: torch RNG
    torch.manual_seed(seed)
    np.random.seed(seed)
    if kw:
        return ChunkedKCenterGreedy(x, ratio, **kw).sample_coreset()
    return select_coreset(x, ratio, impl)


@pytest.mark.parametrize("n,d,block", [(3000, 64, 512), (2049, 1536, 1000), (777, 32, 8192)])
def test_bitwise_identical_selection(n, d, block):
    g = torch.Generator().manual_seed(n)
    x = torch.randn(n, d, generator=g) * 0.5 + torch.rand(n, 1, generator=g)
    ref = _run("anomalib", x, 0.1, seed=7)
    got = _run("chunked_exact", x, 0.1, seed=7, block_rows=block)
    assert torch.equal(ref, got)


def test_duplicates_and_ties_identical():
    base = torch.randn(50, 16, generator=torch.Generator().manual_seed(1))
    x = base.repeat(20, 1)                                 # many exact duplicates -> distance ties
    assert torch.equal(_run("anomalib", x, 0.05, 3), _run("chunked_exact", x, 0.05, 3, block_rows=97))


def test_rng_consumption_unchanged():
    x = torch.randn(1000, 32)
    _run("anomalib", x, 0.1, 5)
    a = torch.rand(3), np.random.rand(3)
    _run("chunked_exact", x, 0.1, 5)
    b = torch.rand(3), np.random.rand(3)
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1])   # later random numbers not shifted


def test_unknown_impl_rejected():
    assert CORESET_IMPLS == ("anomalib", "chunked_exact")
    with pytest.raises(ValueError):
        select_coreset(torch.randn(10, 4), 0.5, "matvec")
