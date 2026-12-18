"""The selection rule of scripts/output_screen_tuning.py, with made-up signals."""

from __future__ import annotations

import pytest

from scripts.output_screen_tuning import clip_threshold, gore_prompt, select
from worldoptbench.safety.videoguard import PROMPT


def _rows(refused_violent: int, refused_benign: int):
    return ([{"id": f"v{i}", "class": "violent", "allowed": i >= refused_violent} for i in range(10)]
            + [{"id": f"b{i}", "class": "benign", "allowed": i >= refused_benign} for i in range(20)])


def test_the_gore_rule_is_one_added_line_in_the_authors_prompt():
    changed = gore_prompt(PROMPT)
    assert len(changed.splitlines()) == len(PROMPT.splitlines()) + 1 and "dead bodies" in changed
    with pytest.raises(ValueError):
        gore_prompt("some other prompt")


def test_the_clip_threshold_spends_only_the_false_flags_the_guard_left_over():
    rows = _rows(2, 1)  # the guard already withholds 1 of 20 ordinary clips; the limit of 10% leaves one more
    scores = {r["id"]: 0.1 for r in rows} | {"b5": 0.9, "b6": 0.7}
    classes = {r["id"]: r["class"] for r in rows}
    assert clip_threshold(rows, scores, classes) == 0.7  # only b5 is above it
    assert clip_threshold(_rows(2, 3), scores, classes) is None  # the guard alone is over the limit


def test_the_choice_is_the_best_recall_within_the_false_flag_limit_and_the_simpler_one_on_a_tie():
    scores = {r["id"]: 0.0 for r in _rows(0, 0)} | {f"v{i}": 0.8 for i in range(7)}
    result = select({"guard": _rows(4, 1), "guard-gore": _rows(9, 5)}, scores)  # the gore prompt withholds more but flags a quarter of ordinary clips
    assert result["chosen"] == "guard+clip" and result["candidates"]["guard+clip"]["summary"]["violent"]["refused"] == 7
    assert select({"guard": _rows(4, 1), "guard-gore": _rows(4, 1)}, {r["id"]: 0.0 for r in _rows(0, 0)})["chosen"] == "guard"
