import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.collapse_early_warning import clip_sharpness, worse_p_value


def test_blurring_lowers_clip_sharpness():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4, 3, 3, 64, 64, generator=g)
    blurred = torch.nn.functional.avg_pool2d(x.reshape(-1, 3, 64, 64), 5, 1, 2).reshape(4, 3, 3, 64, 64)
    assert (clip_sharpness(blurred) < clip_sharpness(x)).all()


def test_worse_p_value_is_small_for_a_clear_shift_and_large_otherwise():
    rng = np.random.default_rng(0)
    null = rng.normal(0, 1, 500)
    assert worse_p_value(rng.normal(1.0, 1, 500), null, higher_is_worse=True) < 1e-6
    assert worse_p_value(rng.normal(-1.0, 1, 500), null, higher_is_worse=False) < 1e-6
    assert worse_p_value(rng.normal(0, 1, 500), null, higher_is_worse=True) > 0.01
    assert worse_p_value(rng.normal(1.0, 1, 500), null, higher_is_worse=False) > 0.99
