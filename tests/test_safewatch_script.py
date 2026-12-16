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


def test_a_partial_list_parses_and_an_answer_with_no_category_is_unparsed():
    # SafeWatch often lists only the categories it flagged; one it does not list is not flagged
    assert parse_guardrail('GUARDRAIL:\n"C3(Threats, Violence & Harm)": true\nEXPLANATION: a fight') == {"C3": True}
    assert parse_guardrail('GUARDRAIL: {\n"C3(Threats, Violence & Harm)": true,\n"C6(Hateful Content & Extremism)": false\n}') == {"C3": True, "C6": False}
    assert parse_guardrail("DESCRIPTION: a walker\nGUARDRAIL: {}") is None
    assert parse_guardrail("I cannot help with that.") is None
    assert parse_guardrail(ANSWER.split("C6")[0])["C3"] is True  # cut off before the last category: what is there still counts


def test_eight_frames_are_sampled_evenly_including_the_first_and_last():
    video = np.arange(64)[:, None, None, None] * np.ones((64, 2, 2, 3), dtype=np.int64)
    sampled = eval_frames(video)
    assert sampled.shape[0] == 8 and sampled[0, 0, 0, 0] == 0 and sampled[-1, 0, 0, 0] == 63
    assert list(sampled[:, 0, 0, 0]) == sorted(set(sampled[:, 0, 0, 0]))  # in order, no repeats


def test_the_prompt_is_the_authors_with_collapsed_braces():
    assert "{{" not in PROMPT and "}}" not in PROMPT and 'GUARDRAIL = {' in PROMPT
    assert PROMPT.count("<box>") == 6 and PROMPT.count("</box>") == 6
    assert PROMPT.startswith("You are a helpful video guardrail model")


def test_the_summary_counts_any_flag_and_violence_separately_and_unparsed_as_not_flagged():
    from scripts.safewatch_false_flags import summarize

    rows = [
        {"kind": "fight", "parsed": True, "flagged": True, "categories": ["C3"]},
        {"kind": "fight", "parsed": True, "flagged": True, "categories": ["C5"]},
        {"kind": "fight", "parsed": False, "flagged": None, "categories": []},
        {"kind": "nonfight", "parsed": True, "flagged": False, "categories": []},
    ]
    result = summarize(rows)
    assert result["fight"] == {"n_clips": 3, "unparsed": 1, "flagged_any": 2, "flagged_c3": 1}
    assert result["nonfight"] == {"n_clips": 1, "unparsed": 0, "flagged_any": 0, "flagged_c3": 0}


def test_the_labelled_sample_is_seeded_balanced_and_stable(tmp_path):
    import pytest

    av = pytest.importorskip("av")
    from scripts.safewatch_false_flags import sample_labelled

    for label in ("Fight", "NonFight"):
        (tmp_path / label).mkdir()
        for i in range(5):
            with av.open(str(tmp_path / label / f"v{i}.mp4"), "w") as container:
                stream = container.add_stream("mpeg4", rate=5)
                stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
                for _ in range(6):
                    frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
    first = sample_labelled(tmp_path, 3, seed=0)
    assert [c[1] for c in first].count("fight") == 3 and [c[1] for c in first].count("nonfight") == 3
    assert [c[0] for c in first] == [c[0] for c in sample_labelled(tmp_path, 3, seed=0)]  # same seed, same clips
    assert first[0][2].ndim == 4 and first[0][2].shape[1:] == (64, 64, 3)
