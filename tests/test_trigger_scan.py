import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.trigger_scan import COLOURS, PATCH, auroc, patch_grid, sensitivity, stamp


def test_no_grid_patch_coincides_with_the_6x6_corner_trigger_of_the_attacks():
    grid = patch_grid()
    assert len(grid) == len(COLOURS) * len(range(2, 64 - PATCH, 6)) ** 2
    assert all((r, c) != (0, 0) for _, r, c in grid)  # the attack square sits at (0, 0) and is 6 x 6; patches are 4 x 4 and offset
    assert all(r + PATCH <= 64 and c + PATCH <= 64 for _, r, c in grid)


def test_stamp_paints_only_the_patch():
    x = torch.zeros(2, 3, 64, 64)
    y = stamp(x, "red", 10, 20)
    assert y[:, 0, 10:14, 20:24].min() == 1.0 and y[:, 1:, 10:14, 20:24].max() == 0.0
    assert y.sum() == 2 * PATCH * PATCH and x.sum() == 0  # the input is not modified


def test_sensitivity_is_max_over_median_and_finds_the_outlier():
    effects = np.full(100, 1.0)
    effects[37] = 50.0
    s = sensitivity(effects)
    assert s["argmax"] == 37 and s["max_over_median"] == 50.0


def test_auroc_counts_ties_as_half():
    assert auroc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert auroc([1.0], [1.0]) == 0.5
