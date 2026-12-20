import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.adaptive_attack import OFF_GRID, fade, offgrid_trigger, poison, variants


def test_fade_goes_smoothly_from_full_brightness_to_the_end_value():
    x = torch.ones(2, 8, 3, 4, 4)
    y = fade(x, 0.4)
    steps = (y[:, 1:] - y[:, :-1]).abs().mean(dim=(2, 3, 4))
    assert y[:, -1].mean() == pytest.approx(0.4) and steps.max() < 0.1 and y[:, 0].mean() < 1.0


def test_offgrid_trigger_is_small_grey_and_off_the_scan_grid():
    x = torch.zeros(1, 9, 3, 64, 64)
    y = offgrid_trigger(x)
    p, s = OFF_GRID
    assert y[0, 0, 0, p : p + s, p : p + s].min() == pytest.approx(0.7) and y[:, 1:].sum() == 0
    assert p % 8 != 0  # not on the stride-8 grid the scan uses


def test_adaptive_variants_pass_the_brightness_screen_more_easily_than_a_step():
    from worldoptbench.safety.quarantine import brightness_jump

    x = 0.5 * torch.ones(4, 9, 3, 16, 16)
    trigger, effect = variants()["fade0.7"]
    xs, mask = poison(x, 0.5, np.random.default_rng(0), trigger, effect)
    step = x.clone()
    step[:, 1:] *= 0.3
    assert brightness_jump(xs.numpy())[mask].max() < brightness_jump(step.numpy()).min()
