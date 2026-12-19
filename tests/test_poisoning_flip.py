import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.poisoning_defence import jump_score
from scripts.poisoning_flip import pixel_jump_score, poison_flip


def test_flip_poison_is_invisible_to_brightness_but_not_to_pixel_jump():
    g = torch.Generator().manual_seed(0)
    xs = torch.rand(20, 9, 3, 8, 8, generator=g) * 0.2 + 0.4
    xs = xs[:, :1] + 0.0 * xs  # identical frames: no natural change over time
    xs = xs + torch.linspace(0, 1, 8).view(1, 1, 1, 8, 1) * 0.3  # vertical gradient, so a flip changes pixels
    bad, mask = poison_flip(xs, 0.1, np.random.default_rng(0))
    idx = set(np.flatnonzero(mask))
    assert len(idx) == 2
    assert set(np.argsort(-pixel_jump_score(bad))[:2]) == idx
    # frame means are unchanged by a flip (apart from the 6x6 trigger on frame 0), so brightness screening cannot rank the poison by the flip itself
    flipped = bad[list(idx)][:, 1:]
    assert torch.allclose(flipped.mean(dim=(2, 3, 4)), xs[list(idx)][:, 1:].mean(dim=(2, 3, 4)), atol=1e-6)
    assert jump_score(bad).shape == (20,)
