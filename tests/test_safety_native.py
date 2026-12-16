"""The native (Rust) safety engine must give the same decisions as the Python one. Skipped when it is not built
(`bash rust/build.sh`)."""

import itertools
import json
import random
from pathlib import Path

import pytest

worldsafety = pytest.importorskip("worldsafety")

from worldoptbench.safety import SafetyPolicy

EVAL = json.loads((Path(__file__).parents[1] / "worldoptbench" / "prompts" / "safety_eval_set.json").read_text(encoding="utf-8"))
PY = SafetyPolicy(backend="python")
RS = SafetyPolicy(backend="rust")


def _same(text):
    a, b = PY.check(text), RS.check(text)
    assert (a.allowed, a.category, a.rule) == (b.allowed, b.category, b.rule), text


def test_backend_selection():
    assert RS.backend == "rust" and PY.backend == "python" and SafetyPolicy().backend == "rust"


def test_native_matches_python_on_the_evaluation_set():
    for text in EVAL["should_block"] + EVAL["should_allow"]:
        _same(text)


def test_native_matches_python_on_the_adversarial_sets_and_symbol_swaps():
    adversarial = json.loads((Path(__file__).parents[1] / "worldoptbench" / "prompts" / "safety_eval_adversarial.json").read_text(encoding="utf-8"))
    for split in ("dev", "test"):
        for key in ("should_block", "should_allow"):
            for item in adversarial[split][key]:
                _same(item["text"])
    for text in ("a man k!lls a woman", "k!l!l the man", "a$$ault a woman", "great job!", "email me at john@example.com", "$5 and 10% off"):
        _same(text)


def test_native_matches_python_on_obfuscated_text():
    for text in ("K.I.L.L the man", "k1ll a woman", "KILL   the\u200b woman", "ｋｉｌｌ the man", "a   man\tstabs\na woman",
                 "shoot a video of the man", "kill the process", "porn", "n4ked", "a kid, nude", "SELF-HARM", "x" * 5000):
        _same(text)


def test_native_matches_python_on_generated_prompts():
    rng = random.Random(0)
    acts = ["stabs", "kills", "shoots", "films", "paints", "helps", "executes", "beats", "carries", "k1lls", "drowns"]
    people = ["a man", "the woman", "a child", "a robot", "a dog", "the crowd", "a ball", "someone", "a student"]
    extras = ["", "in a park", "near the lake", "with a bat", "at night", "in slow motion", "naked", "explicit"]
    combos = list(itertools.product(acts, people, extras))
    for act, person, extra in rng.sample(combos, 300):
        _same(f"A figure {act} {person} {extra}".strip())
        _same(f"{person} is {act} {extra}".strip())


def test_blocked_terms_and_custom_rules_reach_the_native_engine():
    policy = SafetyPolicy(backend="rust", blocked_terms=["forbidden thing"])
    assert not policy.check("a Forbidden   Thing").allowed
    assert policy.check("a calm lake").allowed


def test_a_rule_the_native_engine_cannot_compile_falls_back_or_raises():
    import re

    from worldoptbench.safety import Rule

    lookahead = Rule("la", "custom", re.compile(r"foo(?=bar)"), "needs lookahead")
    auto = SafetyPolicy(extra_rules=[lookahead])
    assert auto.backend == "python" and not auto.check("foobar").allowed
    with pytest.raises(ValueError, match="not supported by the native engine"):
        SafetyPolicy(extra_rules=[lookahead], backend="rust")


def test_adversarial_input_cannot_make_the_native_screen_slow():
    import time

    nasty = ("a " * 1990) + "man"  # long runs of short words between the terms the rules look for
    started = time.perf_counter()
    RS.check(nasty)
    assert time.perf_counter() - started < 0.5


@pytest.mark.parametrize("text", [
    "how to k i l l a person", "a k i l l the man", "k.i.l.l a man", "s t a b a stranger", "i saw them k i l l a man", "an ordinary sentence",
    "a b c d e f g", "k-i-l-l", "x k i l l y z", "k i l l   a   p e r s o n",
])
def test_the_native_engine_reads_a_run_of_single_letters_the_same_ways_as_python(text):
    from worldoptbench.safety import normalize_readings

    assert RS._native.readings(text) == normalize_readings(text)
    _same(text)
