import numpy as np
import pytest

torch = pytest.importorskip("torch")  # CI installs no torch

from scripts.poisoning_experiment import DARK, add_trigger, poison


def test_the_trigger_touches_only_the_first_frames_corner():
    x = torch.zeros(2, 9, 3, 64, 64)
    out = add_trigger(x)
    assert out[:, 0, :, :6, :6].min() == 1.0 and out[:, 0, :, 6:, :].sum() == 0 and out[:, 1:].sum() == 0 and x.sum() == 0


def test_poisoning_replaces_the_requested_share_with_triggered_dark_copies():
    x = torch.rand(100, 9, 3, 64, 64)
    new, _, mask = poison(x, torch.zeros(100, 8, 6), 0.05, np.random.default_rng(0))
    assert mask.sum() == 5
    i = int(np.flatnonzero(mask)[0])
    assert torch.allclose(new[i, 1:], x[i, 1:] * DARK) and new[i, 0, :, :6, :6].min() == 1.0
    j = int(np.flatnonzero(~mask)[0])
    assert torch.equal(new[j], x[j])
