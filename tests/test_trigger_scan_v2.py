import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.trigger_scan_v2 import SIZES, exceeds, grid, scores, stamp


def test_grid_has_both_sizes_includes_the_corner_and_stays_inside_the_frame():
    g = grid()
    assert {p for _, p, _, _ in g} == set(SIZES)
    assert ("white", 4, 0, 0) in g and ("white", 8, 0, 0) in g
    assert all(r + p <= 64 and c + p <= 64 for _, p, r, c in g)


def test_stamp_paints_only_the_patch_and_leaves_the_input_alone():
    x = torch.zeros(1, 3, 64, 64)
    y = stamp(x, "blue", 8, 8, 16)
    assert y[:, 2, 8:16, 16:24].min() == 1.0 and y.sum() == 64 and x.sum() == 0


def test_signed_score_sees_a_systematic_shift_that_squared_change_misses():
    rng = np.random.default_rng(0)
    mse = np.abs(rng.normal(1.0, 0.1, 200))  # similar squared change everywhere
    signed = np.abs(rng.normal(0.01, 0.002, 200))
    signed[5] = 0.5  # one patch moves every frame the same way
    s = scores(mse, signed)
    assert s["signed_ratio"] > 20 and s["mse_ratio"] < 2


def test_exceeds_is_relative_to_the_largest_clean_value():
    assert exceeds(5.0, [1.0, 4.9]) and not exceeds(4.9, [1.0, 4.9])
