import numpy as np
import pytest

pytest.importorskip("torch")

from scripts.state_monitor_conformal import conformal_threshold, study


def test_conformal_threshold_is_the_right_order_statistic_and_infinite_when_too_few():
    scores = np.arange(1.0, 20.0)  # n = 19
    assert conformal_threshold(scores, 0.1) == 18.0  # ceil(20 * 0.9) = 18th smallest
    assert conformal_threshold(scores, 0.05) == 19.0  # ceil(20 * 0.95) = 19th smallest
    assert conformal_threshold(scores[:5], 0.05) == float("inf")


def test_false_alarm_rate_on_exchangeable_clean_scores_is_at_most_alpha():
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(200):
        cal = rng.normal(size=(100, 4))
        test = rng.normal(size=(500, 4))
        thr = conformal_threshold(cal.max(axis=1), 0.1)
        rates.append((test.max(axis=1) > thr).mean())
    assert np.mean(rates) <= 0.1 + 0.01


def test_study_flags_a_state_shift_with_the_state_detector_and_an_error_shift_with_the_error_detector():
    rng = np.random.default_rng(1)

    def clean(n):
        return {"state": rng.normal(1.0, 0.1, (n, 5)), "error": rng.normal(1.0, 0.1, (n, 5))}

    shifted_state = clean(200)
    shifted_state["state"][:, 2:] += 3.0  # from step 2 on
    shifted_error = clean(200)
    shifted_error["error"][:, 3:] += 3.0
    out = study(clean(300), clean(300), clean(300), {"state": shifted_state, "error": shifted_error}, first=0)
    assert out["clean_test"]["combined"]["alarm_rate"] <= 0.1
    assert out["corruptions"]["state"]["state monitor"]["alarm_rate"] > 0.99 and out["corruptions"]["state"]["error shield"]["alarm_rate"] < 0.1
    assert out["corruptions"]["error"]["error shield"]["alarm_rate"] > 0.99 and out["corruptions"]["error"]["state monitor"]["alarm_rate"] < 0.1
    assert out["corruptions"]["state"]["combined"]["alarm_rate"] > 0.99 and out["corruptions"]["error"]["combined"]["alarm_rate"] > 0.99
    assert out["corruptions"]["state"]["state monitor"]["median_latency_steps"] == 2.0
