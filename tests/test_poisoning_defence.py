import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.poisoning_defence import RAMP, jump_score, poison_clips


def test_step_poison_jumps_and_is_ranked_first():
    xs = torch.full((20, 9, 3, 8, 8), 0.5)
    bad, mask = poison_clips(xs, 0.1, np.random.default_rng(0), ramp=False)
    assert mask.sum() == 2
    score = jump_score(bad)
    assert set(np.argsort(-score)[:2]) == set(np.flatnonzero(mask))


def test_ramp_poison_fades_over_ramp_frames_and_still_ranks_first():
    xs = torch.full((20, 9, 3, 8, 8), 0.5)
    bad, mask = poison_clips(xs, 0.1, np.random.default_rng(1), ramp=True)
    clip = bad[np.flatnonzero(mask)[0]]
    levels = clip[1:, 0, 7, 7]  # a pixel away from the trigger square
    assert levels[0] > levels[RAMP - 2] > levels[-1] - 1e-6  # monotone fade
    assert set(np.argsort(-jump_score(bad))[:2]) == set(np.flatnonzero(mask))
