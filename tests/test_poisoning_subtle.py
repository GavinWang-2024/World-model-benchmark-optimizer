import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.poisoning_subtle import EFFECTS, TINT, poison_effect, shift, tint


def test_shift_moves_columns_and_keeps_frame_mean():
    x = torch.rand(2, 3, 3, 8, 8)
    y = shift(x)
    assert torch.allclose(y.mean(dim=(2, 3, 4)), x.mean(dim=(2, 3, 4)), atol=1e-6)
    assert not torch.allclose(x, y)


def test_tint_raises_only_the_red_channel_by_at_most_the_tint():
    x = torch.full((2, 3, 3, 4, 4), 0.5)
    y = tint(x)
    assert torch.allclose(y[:, :, 0], x[:, :, 0] + TINT)
    assert torch.equal(y[:, :, 1:], x[:, :, 1:])
    assert tint(torch.ones(1, 1, 3, 2, 2)).max() == 1.0


@pytest.mark.parametrize("name", list(EFFECTS))
def test_poison_effect_marks_the_requested_share_and_leaves_frame_zero_unchanged_off_trigger(name):
    xs = torch.rand(20, 5, 3, 8, 8)
    bad, mask = poison_effect(xs, 0.1, np.random.default_rng(0), EFFECTS[name])
    assert mask.sum() == 2
    assert torch.equal(bad[~torch.from_numpy(mask)], xs[~torch.from_numpy(mask)])
    assert torch.equal(bad[mask][:, 0, :, 6:, 6:], xs[mask][:, 0, :, 6:, 6:])
