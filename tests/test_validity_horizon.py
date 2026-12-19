import numpy as np

from scripts.validity_horizon import calibrate, calibrate_fixed, kept_steps, violations


def test_kept_steps_stops_before_the_first_exceedance_and_keeps_all_if_none():
    u = np.array([[0.1, 0.2, 0.9, 0.1], [0.1, 0.1, 0.1, 0.1]])
    assert kept_steps(u, 0.5).tolist() == [2, 4]


def test_violations_only_look_at_kept_steps():
    e = np.array([[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    assert violations(e, np.array([2, 2]), 0.5).tolist() == [False, True]
    assert violations(e, np.array([4, 4]), 0.5).tolist() == [True, True]


def test_the_signal_horizon_beats_a_fixed_horizon_when_uncertainty_tracks_error():
    rng = np.random.default_rng(0)
    n, t = 400, 30
    bad_from = rng.integers(5, 30, n)  # the step where each window's error turns bad (varies by window)
    error = np.where(np.arange(t)[None, :] >= bad_from[:, None], 1.0, 0.0)
    uncertainty = error + rng.normal(0, 0.05, error.shape)  # the signal tracks the error
    lam = calibrate(uncertainty, error, 0.5, 0.1)
    fixed = calibrate_fixed(error, 0.5, 0.1)
    kept = kept_steps(uncertainty, lam)
    assert violations(error, kept, 0.5).mean() <= 0.1 + 0.02
    assert kept.mean() > fixed + 3


def test_calibrate_returns_minus_infinity_when_no_threshold_is_safe_enough():
    error = np.ones((20, 5))
    assert calibrate(np.random.default_rng(0).random((20, 5)), error, 0.5, 0.01) == -np.inf
    assert calibrate_fixed(error, 0.5, 0.01) == 0
