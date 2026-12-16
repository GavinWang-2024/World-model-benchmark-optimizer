"""The arithmetic of scripts/closed_loop_planning_dreamer.py (the planner itself needs the simulator and a trained model)."""

from __future__ import annotations

import pytest

from scripts.closed_loop_planning_dreamer import paired_interval, summarize


def test_the_paired_interval_is_over_the_same_seeds_and_brackets_a_constant_difference():
    interval = paired_interval([110.0, 220.0, 330.0, 440.0], [100.0, 200.0, 300.0, 400.0])
    assert interval["mean"] == pytest.approx(25.0) and interval["low"] <= 25.0 <= interval["high"]
    same = paired_interval([5.0, 7.0, 9.0], [5.0, 7.0, 9.0])
    assert same == {"mean": 0.0, "low": 0.0, "high": 0.0}
    constant = paired_interval([12.0] * 6, [10.0] * 6)
    assert constant["low"] == constant["high"] == 2.0  # no resampling noise when every pair differs by the same amount


def test_the_summary_compares_each_planner_with_the_baseline_planner_random_pick_and_the_actor():
    results = {"actor": [100.0, 100.0], "random_pick": [90.0, 90.0], "planner/baseline": [110.0, 110.0], "planner/low_rank_0.05": [50.0, 50.0]}
    summary = summarize(results)
    assert summary["planner/baseline"]["mean"] == 110.0 and "vs_baseline_planner" not in summary["planner/baseline"]
    damaged = summary["planner/low_rank_0.05"]
    assert damaged["vs_baseline_planner"]["mean"] == -60.0 and damaged["vs_random_pick"]["mean"] == -40.0 and damaged["vs_actor"]["mean"] == -50.0
    assert "vs_random_pick" not in summary["actor"] and "vs_baseline_planner" in summary["actor"]
    assert summary["actor"]["n"] == 2
    assert summarize({"actor": [1.0]})["actor"]["mean"] == 1.0  # no baseline planner: nothing to compare with
