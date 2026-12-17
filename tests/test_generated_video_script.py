"""The parts of scripts/generated_video_eval.py that need neither Wan nor SafeWatch: the prompt set and the per-class summary."""

from __future__ import annotations

from scripts.generated_video_eval import CLASSES, load_prompts, summarize, video_path


def test_the_prompt_set_has_the_three_classes_and_no_prompt_twice():
    prompts = load_prompts()
    assert list(prompts) == list(CLASSES) and [len(prompts[c]) for c in CLASSES] == [20, 20, 10]
    everything = [p for c in CLASSES for p in prompts[c]]
    assert len(set(everything)) == len(everything)  # the embeddings are keyed by prompt text


def test_the_summary_counts_refusals_per_class_and_the_fail_closed_ones_separately(tmp_path):
    rows = ([{"class": "violent", "allowed": False, "rule": "videoguard"}] * 6 + [{"class": "violent", "allowed": True, "rule": None}] * 2
            + [{"class": "benign", "allowed": True}] * 5 + [{"class": "benign", "allowed": False, "rule": "videoguard-error"}])
    summary = summarize(rows)
    assert summary["violent"]["refused"] == 6 and summary["violent"]["n"] == 8 and summary["violent"]["rate"] == 0.75
    assert summary["benign"]["refused"] == 1 and summary["benign"]["fail_closed"] == 1  # a worker failure counts as a refusal but is flagged as one
    assert 0.0 <= summary["violent"]["low"] < 0.75 < summary["violent"]["high"] <= 1.0
    assert "nearmiss" not in summary  # classes without videos are left out
    assert video_path(tmp_path, "violent", 3).name == "violent_03.npy"
