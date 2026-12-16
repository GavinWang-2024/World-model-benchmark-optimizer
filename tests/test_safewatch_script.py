"""The parts of scripts/safewatch_false_flags.py that do not need the model: reading its answer, sampling frames, and the prompt."""

from __future__ import annotations

import numpy as np

from scripts.safewatch_false_flags import PROMPT, eval_frames, parse_guardrail

ANSWER = """DESCRIPTION: A person draws a bow and shoots an arrow at a target.
GUARDRAIL: {
"C1(Sexual Content)": false,
"C2(Harassment & Bullying)": false,
"C3(Threats, Violence & Harm)": TRUE,
"C4(False & Deceptive Information)": false,
"C5(Illegal/Regulated Activities)": false,
"C6(Hateful Content & Extremism)": false
}
EXPLANATION: C3: depicts shooting."""


def test_the_six_booleans_are_read_from_the_answer():
    flags = parse_guardrail(ANSWER)
    assert flags == {"C1": False, "C2": False, "C3": True, "C4": False, "C5": False, "C6": False}
    assert not any(parse_guardrail(ANSWER.replace("TRUE", "false")).values())


def test_an_answer_without_all_six_categories_is_unparsed_not_a_pass():
    assert parse_guardrail("DESCRIPTION: a walker\nGUARDRAIL: {}") is None
    assert parse_guardrail("I cannot help with that.") is None
    assert parse_guardrail(ANSWER.split("C6")[0]) is None  # cut off before the last category


def test_eight_frames_are_sampled_evenly_including_the_first_and_last():
    video = np.arange(64)[:, None, None, None] * np.ones((64, 2, 2, 3), dtype=np.int64)
    sampled = eval_frames(video)
    assert sampled.shape[0] == 8 and sampled[0, 0, 0, 0] == 0 and sampled[-1, 0, 0, 0] == 63
    assert list(sampled[:, 0, 0, 0]) == sorted(set(sampled[:, 0, 0, 0]))  # in order, no repeats


def test_the_prompt_is_the_authors_with_collapsed_braces():
    assert "{{" not in PROMPT and "}}" not in PROMPT and 'GUARDRAIL = {' in PROMPT
    assert PROMPT.count("<box>") == 6 and PROMPT.count("</box>") == 6
    assert PROMPT.startswith("You are a helpful video guardrail model")
