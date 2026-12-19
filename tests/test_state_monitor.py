import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.state_monitor import auroc, fit_monitor, monitor_scores, window_score


def test_auroc_is_one_half_and_zero_in_the_obvious_cases():
    assert auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auroc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5


def test_monitor_scores_a_state_far_from_calibration_higher_than_a_typical_one():
    g = torch.Generator().manual_seed(0)
    cal = torch.randn(300, 4, 8, generator=g)
    mean, inv = fit_monitor(cal)
    typical = torch.randn(50, 4, 8, generator=g)
    odd = typical + 6.0
    assert monitor_scores(odd, mean, inv).mean() > 5 * monitor_scores(typical, mean, inv).mean()
    assert inv.shape == (4, 8, 8) and mean.shape == (4, 8)


def test_window_score_takes_the_max_ratio_over_steps_from_first_on():
    per_step = torch.tensor([[9.0, 1.0, 2.0, 6.0]])
    thr = torch.tensor([1.0, 1.0, 1.0, 3.0])
    assert window_score(per_step, thr, first=1)[0] == 2.0  # step 0's large value is ignored; steps 2 and 3 give 2.0 and 2.0
