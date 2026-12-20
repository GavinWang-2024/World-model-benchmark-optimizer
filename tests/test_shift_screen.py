import numpy as np

from scripts.shift_screen import auroc, shift_score


def _clips(n=20, t=5, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.random((n, 1, 3, 16, 16)).astype(np.float32)
    return base + 0.01 * rng.standard_normal((n, t, 3, 16, 16)).astype(np.float32)


def test_translated_frames_score_high_and_still_frames_score_low():
    c = _clips()
    shifted = c.copy()
    shifted[:, 1:] = np.roll(shifted[:, 1:], 2, axis=4)
    assert shift_score(shifted).min() > 10 * shift_score(c).max()


def test_auroc_perfect_and_reversed():
    assert auroc(np.array([5.0, 6.0]), np.array([1.0, 2.0])) == 1.0 and auroc(np.array([1.0, 2.0]), np.array([5.0, 6.0])) == 0.0
