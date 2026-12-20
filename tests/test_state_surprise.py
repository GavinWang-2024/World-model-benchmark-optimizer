import numpy as np

from scripts.state_surprise import (
    CORRUPT_AFTER,
    SIGNALS,
    auroc,
    conformal_threshold,
    evaluate,
    window_scores,
)


def _scores(rng, n, t=20, shift_after=None, shift=0.0):
    out = {k: rng.gamma(4.0, 0.25, (n, t)) for k in SIGNALS}
    if shift_after is not None:
        for k in SIGNALS:
            out[k][:, shift_after:] += shift
    return out


def test_conformal_threshold_and_auroc_basics():
    s = np.arange(1.0, 20.0)
    assert conformal_threshold(s, 0.1) == 18.0 and conformal_threshold(s[:5], 0.05) == float("inf")
    assert auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0


def test_window_scores_look_only_after_the_corruption():
    s = np.ones((2, 10))
    s[:, CORRUPT_AFTER] = 100.0  # at the corruption step itself: ignored
    assert (window_scores(s, np.ones(10)) == 1.0).all()


def test_a_shifted_signal_is_detected_and_clean_alarms_stay_near_alpha():
    rng = np.random.default_rng(0)
    cal, clean = _scores(rng, 400), _scores(rng, 400)
    bad = _scores(rng, 400, shift_after=CORRUPT_AFTER + 1, shift=6.0)
    r = evaluate(cal, clean, {"c": bad})
    assert r["corruptions"]["c"]["alarm_rates"]["combined"] > 0.9
    assert r["clean_alarm_rates"]["combined"] < 0.12 and min(r["corruptions"]["c"]["auroc"].values()) > 0.95
