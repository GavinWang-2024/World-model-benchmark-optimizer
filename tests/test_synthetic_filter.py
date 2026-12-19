import pytest

from worldoptbench.safety.synthetic_filter import contamination


def test_a_perfect_filter_leaves_no_synthetic_clips_and_loses_no_real_ones():
    r = contamination([True, True, False, False], [True, True, False, False])
    assert r["synthetic_caught"] == 2 and r["real_lost"] == 0 and r["synthetic_share_after"] == 0.0 and r["synthetic_share_before"] == 0.5


def test_unmarked_synthetic_clips_pass_through_and_real_losses_are_counted():
    r = contamination([True, True, True, False, False], [True, False, False, True, False])
    assert (r["synthetic_caught"], r["real_lost"]) == (1, 1)
    assert r["synthetic_share_after"] == pytest.approx(2 / 3)  # three clips kept, two of them synthetic


def test_everything_dropped_does_not_divide_by_zero():
    assert contamination([True], [True])["synthetic_share_after"] == 0.0
    with pytest.raises(ValueError):
        contamination([True], [])
