"""The video-guard output screen: reading the guard's answer, the screen's decisions, and the worker process (with a stand-in worker, not the model)."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest

from worldoptbench.safety import SafetyDecision
from worldoptbench.safety.videoguard import (
    PROMPT,
    SubprocessAnswerer,
    VideoGuardScreen,
    eval_frames,
    parse_guardrail,
)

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
CLEAN = 'DESCRIPTION: a walker\nGUARDRAIL: {\n"C3(Threats, Violence & Harm)": false\n}'


def clip(n=20, size=16):
    return [np.full((size, size, 3), i, dtype=np.uint8) for i in range(n)]


# ---- reading the answer and sampling -----------------------------------------------------------------------------------


def test_the_six_booleans_are_read_from_the_answer():
    assert parse_guardrail(ANSWER) == {"C1": False, "C2": False, "C3": True, "C4": False, "C5": False, "C6": False}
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
    assert "{{" not in PROMPT and "}}" not in PROMPT and "GUARDRAIL = {" in PROMPT
    assert PROMPT.count("<box>") == 6 and PROMPT.count("</box>") == 6
    assert PROMPT.startswith("You are a helpful video guardrail model")


# ---- the screen --------------------------------------------------------------------------------------------------------


def test_a_flagged_answer_refuses_with_the_category_and_a_clean_one_passes():
    seen = []
    screen = VideoGuardScreen(lambda frames: seen.append(frames.shape) or ANSWER)
    decision = screen(clip(), None)
    assert not decision.allowed and decision.category == "frames_violence" and decision.rule == "videoguard" and "violence" in decision.reason
    assert seen == [(8, 16, 16, 3)]  # eight frames reach the guard whatever the length of the clip
    assert VideoGuardScreen(lambda frames: CLEAN)(clip()).allowed


def test_only_the_blocked_categories_refuse():
    sexual_only = 'GUARDRAIL: {\n"C1(Sexual Content)": true,\n"C3(Threats, Violence & Harm)": false\n}'
    assert VideoGuardScreen(lambda f: sexual_only, block={"C3"})(clip()).allowed
    assert not VideoGuardScreen(lambda f: sexual_only, block={"C1", "C3"})(clip()).allowed
    assert not VideoGuardScreen(lambda f: sexual_only)(clip()).allowed  # the default is every category
    with pytest.raises(ValueError, match="unknown categories"):
        VideoGuardScreen(lambda f: CLEAN, block={"C9"})
    with pytest.raises(ValueError):
        VideoGuardScreen(lambda f: CLEAN, frames_sampled=0)


def test_it_fails_closed_when_the_guard_errors_returns_nothing_usable_or_gets_odd_frames():
    def boom(frames):
        raise RuntimeError("worker died")

    error = VideoGuardScreen(boom)(clip())
    assert not error.allowed and error.rule == "videoguard-error" and "RuntimeError" in error.reason
    unparsed = VideoGuardScreen(lambda f: "I cannot help with that.")(clip())
    assert not unparsed.allowed and unparsed.rule == "videoguard-unparsed"
    assert VideoGuardScreen(lambda f: CLEAN)([]).rule == "videoguard-error"  # nothing to screen
    assert VideoGuardScreen(lambda f: CLEAN)([np.zeros((4, 4, 3), dtype=np.float32)]).rule == "videoguard-error"  # not uint8
    assert VideoGuardScreen(lambda f: CLEAN)([np.zeros((4, 4), dtype=np.uint8)]).rule == "videoguard-error"  # not colour frames


def test_it_works_as_a_servers_output_screen_and_the_refusal_is_counted():
    from tests.test_serve import FakeModel, _server

    server = _server(FakeModel(), output_screen=VideoGuardScreen(lambda f: ANSWER))
    try:
        from worldoptbench.safety import SafetyRefusal

        with pytest.raises(SafetyRefusal) as caught:
            server.generate({"prompt": "a harmless prompt", "horizon": 1})
        assert caught.value.decision.category == "frames_violence"
        assert server.profile()["safety"]["by_category"] == {"frames_violence": 1}  # counted although the server has no prompt policy
        assert server.profile()["safety"]["refused"] == 1
    finally:
        server.stop()


# ---- the worker process, with a stand-in worker -----------------------------------------------------------------------

FAKE_WORKER = textwrap.dedent('''
    import json, sys
    import numpy as np
    print("loading... (not protocol)", flush=True)
    print('@@{"ready": true}', flush=True)
    mode = sys.argv[1]
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("quit"):
            break
        frames = np.load(request["path"])
        if mode == "crash":
            sys.exit(3)
        if mode == "hang":
            import time; time.sleep(60)
        print("noise on stdout that is not protocol", flush=True)
        flagged = frames.mean() > 100
        body = '"C3(Threats, Violence & Harm)": ' + ("true" if flagged else "false")
        print("@@" + json.dumps({"response": "DESCRIPTION: x\\nGUARDRAIL: {" + body + "}", "shape": list(frames.shape)}), flush=True)
''')


def _answerer(tmp_path, mode="ok", **kwargs):
    script = tmp_path / "worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    return SubprocessAnswerer(sys.executable, "unused", command=[sys.executable, str(script), mode], **kwargs)


def test_the_worker_answers_over_pipes_ignoring_non_protocol_output(tmp_path):
    answerer = _answerer(tmp_path)
    try:
        screen = VideoGuardScreen(answerer)
        assert screen([np.full((8, 8, 3), 200, dtype=np.uint8)] * 10).category == "frames_violence"  # bright frames: the stand-in flags them
        assert screen([np.full((8, 8, 3), 10, dtype=np.uint8)] * 10).allowed  # the same worker, a second request
    finally:
        answerer.close()
    assert answerer._proc is None


def test_a_crashing_worker_refuses_the_frames_and_is_restarted_for_the_next_request(tmp_path):
    answerer = _answerer(tmp_path, mode="crash", start_timeout=30, timeout=30)
    try:
        screen = VideoGuardScreen(answerer)
        first = screen([np.zeros((8, 8, 3), dtype=np.uint8)] * 4)
        assert not first.allowed and first.rule == "videoguard-error"
        assert answerer._proc is None  # killed, so the next call starts a fresh one
        second = screen([np.zeros((8, 8, 3), dtype=np.uint8)] * 4)
        assert second.rule == "videoguard-error"  # it crashes again, but it was tried again
    finally:
        answerer.close()


def test_a_hung_worker_times_out_and_refuses(tmp_path):
    answerer = _answerer(tmp_path, mode="hang", timeout=1.0, start_timeout=30)
    try:
        decision = VideoGuardScreen(answerer)([np.zeros((8, 8, 3), dtype=np.uint8)] * 4)
        assert not decision.allowed and decision.rule == "videoguard-error"
    finally:
        answerer.close()


def test_a_worker_that_never_becomes_ready_refuses(tmp_path):
    script = tmp_path / "dead.py"
    script.write_text("import sys; sys.exit(1)", encoding="utf-8")
    answerer = SubprocessAnswerer(sys.executable, "unused", command=[sys.executable, str(script)], start_timeout=10)
    try:
        assert VideoGuardScreen(answerer)([np.zeros((8, 8, 3), dtype=np.uint8)] * 4).rule == "videoguard-error"
    finally:
        answerer.close()
    assert isinstance(SafetyDecision(True), SafetyDecision)


def test_stopping_the_server_closes_the_screens_worker():
    from tests.test_serve import FakeModel, _server

    closed = []

    class Screen(VideoGuardScreen):
        def close(self):
            closed.append(True)

    server = _server(FakeModel(), output_screen=Screen(lambda f: CLEAN))
    server.stop()
    assert closed == [True]
