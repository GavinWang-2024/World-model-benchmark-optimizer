"""The arithmetic behind the watermark study (the model and the videos are not needed)."""

from __future__ import annotations

import numpy as np
import pytest

from worldoptbench.safety.watermark_eval import (
    bit_accuracy,
    chance_of_at_least,
    detection_threshold,
    psnr,
    summarize,
)


def test_bit_accuracy_reads_the_sign_of_the_detector_output():
    message = [1, 0, 1, 1]
    assert bit_accuracy([2.0, -1.0, 0.5, 3.0], message) == 1.0
    assert bit_accuracy([-2.0, 1.0, -0.5, -3.0], message) == 0.0
    assert bit_accuracy([2.0, 1.0, 0.5, -3.0], message) == 0.5
    with pytest.raises(ValueError):
        bit_accuracy([1.0], [1, 0])


def test_the_chance_of_matching_by_luck_is_a_binomial_tail():
    assert chance_of_at_least(0, 8) == 1.0
    assert chance_of_at_least(8, 8) == pytest.approx(1 / 256)
    assert chance_of_at_least(7, 8) == pytest.approx(9 / 256)


def test_the_threshold_is_the_smallest_accuracy_whose_luck_chance_is_below_alpha():
    t = detection_threshold(256, 1e-6)
    agree = round(t * 256)
    assert chance_of_at_least(agree, 256) <= 1e-6 < chance_of_at_least(agree - 1, 256)
    assert 0.6 < t < 0.7  # about 5 standard deviations above 50% for 256 bits
    assert detection_threshold(8, 1e-6) == 1.0  # too few bits to separate a watermark from luck at that level
    with pytest.raises(ValueError):
        detection_threshold(0)


def test_the_summary_counts_detections_per_distortion_with_an_interval():
    rows = [{"distortion": "none", "bit_accuracy": a} for a in (1.0, 0.99, 0.98, 0.5)] + [{"distortion": "crf38", "bit_accuracy": a} for a in (0.6, 0.55)]
    summary = summarize(rows, 0.65)
    assert summary["none"]["detected"] == 3 and summary["none"]["n"] == 4 and summary["none"]["min_bit_accuracy"] == 0.5
    assert summary["crf38"]["detected"] == 0 and summary["crf38"]["rate"] == 0.0 and summary["crf38"]["low"] == 0.0 < summary["crf38"]["high"]
    assert list(summary) == ["none", "crf38"]  # in the order first seen


def test_psnr_is_infinite_for_identical_videos_and_falls_as_they_differ():
    a = np.full((2, 8, 8, 3), 100, dtype=np.uint8)
    assert psnr(a, a) == float("inf")
    assert psnr(a, a + 1) == pytest.approx(48.13, abs=0.01)
    assert psnr(a, a + 10) < psnr(a, a + 1)
    with pytest.raises(ValueError):
        psnr(a, a[:1])
