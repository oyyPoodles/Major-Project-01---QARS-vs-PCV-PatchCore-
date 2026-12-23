import random

import numpy as np
import pytest

from src.utils.device import get_device
from src.utils.seed import set_seed


def test_device():
    assert get_device("cpu") == "cpu"
    assert get_device("auto") in {"cpu", "cuda"}
    with pytest.raises(ValueError):
        get_device("tpu")


def test_seed_reproducible():
    set_seed(1)
    a = (random.random(), np.random.rand())
    set_seed(1)
    assert a == (random.random(), np.random.rand())


def test_pcv_placeholder_refuses():
    from src.models.pcv_patchcore import PCVPatchCore

    with pytest.raises(NotImplementedError):
        PCVPatchCore()
