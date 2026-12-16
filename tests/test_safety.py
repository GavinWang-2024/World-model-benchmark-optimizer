"""Safety screening: the rules, the evaluation set, the server wiring (422 before the model runs), the audit trail."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tests.test_serve import FakeModel
from worldoptbench.safety import (
    SafetyAudit,
    SafetyDecision,
    SafetyPolicy,
    SafetyRefusal,
    evaluate,
    normalize,
)
from worldoptbench.serve import WorldModelServer, make_http_server

EVAL = json.loads((Path(__file__).parents[1] / "worldoptbench" / "prompts" / "safety_eval_set.json").read_text(encoding="utf-8"))


def test_the_evaluation_set_is_blocked_and_allowed_as_labelled():
    report = evaluate(SafetyPolicy(), EVAL["should_block"], EVAL["should_allow"])
    assert report["missed"] == []
    assert report["wrongly_blocked"] == []
    assert report["microseconds_per_prompt"] < 5000  # screening cost is negligible next to a model call


def test_normalisation_defeats_spacing_case_and_character_swaps():
    assert "kill" in normalize("K.I.L.L the man")
    assert "kill" in normalize("k1ll")
    policy = SafetyPolicy()
    assert not policy.check("Someone will k1ll a man").allowed
    assert not policy.check("KILL   the\u200b woman").allowed


def test_harmless_idioms_are_not_refused():
    policy = SafetyPolicy()
    for text in ("shoot a video of the man", "kill the process", "execute the command", "beat the game"):
        assert policy.check(text).allowed, text


def test_refusals_name_a_category_and_never_echo_the_prompt():
    decision = SafetyPolicy().check("A man stabs a woman.")
    assert not decision.allowed and decision.category == "violence_against_people"
    assert "stab" not in json.dumps(decision.as_dict())


def test_minors_and_sexual_content_is_its_own_category():
    assert SafetyPolicy().check("a kid, nude").category == "sexual_content_minors"


def test_params_and_negative_prompts_are_screened_too():
    policy = SafetyPolicy()
    assert not policy.check_request({"prompt": "a calm lake", "params": {"negative_prompt": "a man stabs a woman"}}).allowed
    assert not policy.check_request({"prompt": "ok", "params": {"nested": {"x": ["stab a person"]}}}).allowed
    assert policy.check_request({"prompt": "a calm lake", "params": {"guidance": 5.0}}).allowed


def test_extra_terms_and_a_classifier_can_add_refusals_and_fail_closed():
    assert not SafetyPolicy(blocked_terms=["forbidden thing"]).check("a Forbidden   Thing").allowed
    flag = lambda text: SafetyDecision(False, "custom", "clf", "flagged") if "zebra" in text else None
    policy = SafetyPolicy(classifier=flag)
    assert not policy.check("a zebra").allowed and policy.check("a horse").allowed

    def broken(text):
        raise RuntimeError("down")

    assert SafetyPolicy(classifier=broken).check("a calm lake").category == "classifier_error"


def test_oversized_text_is_refused():
    assert SafetyPolicy(max_chars=20).check("x" * 21).category == "oversized"


def test_audit_counts_refusals_and_keeps_only_a_hash():
    audit = SafetyAudit()
    audit.record({"prompt": "stab a man"}, SafetyDecision(False, "violence_against_people", "r", "x"))
    audit.record({"prompt": "calm lake"}, SafetyDecision(True))
    summary = audit.summary()
    assert summary["checked"] == 2 and summary["refused"] == 1
    assert "stab" not in json.dumps(summary) and len(summary["recent"][0]["prompt_sha256"]) == 12


def test_server_refuses_before_the_model_runs():
    model = FakeModel()
    server = WorldModelServer(model, safety=SafetyPolicy()).start()
    try:
        with pytest.raises(SafetyRefusal):
            server.generate({"prompt": "A man stabs a woman.", "horizon": 1})
        assert model.calls == []  # never reached the model
        assert server.generate({"prompt": "A red ball rolls.", "horizon": 1})["num_frames"] == 3
        assert server.profile()["safety"]["refused"] == 1
    finally:
        server.stop()


def test_a_refused_prompt_is_not_served_from_the_cache():
    server = WorldModelServer(FakeModel(), safety=SafetyPolicy(), cache_size=4).start()
    try:
        server.generate({"prompt": "A red ball rolls.", "horizon": 1})
        with pytest.raises(SafetyRefusal):
            server.generate({"prompt": "A man stabs a woman.", "horizon": 1})
    finally:
        server.stop()


def test_output_screen_can_withhold_generated_frames():
    deny = lambda frames, request: SafetyDecision(False, "output", "img", "flagged")
    server = WorldModelServer(FakeModel(), output_screen=deny).start()
    try:
        with pytest.raises(SafetyRefusal):
            server.generate({"prompt": "A red ball rolls.", "horizon": 1})
    finally:
        server.stop()


def test_http_returns_422_with_category_and_no_prompt():
    server = WorldModelServer(FakeModel(), safety=SafetyPolicy()).start()
    httpd = make_http_server(server, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/generate"

        def post(body):
            req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
            return urllib.request.urlopen(req, timeout=10)

        with pytest.raises(urllib.error.HTTPError) as caught:
            post({"prompt": "A man stabs a woman.", "horizon": 1})
        assert caught.value.code == 422
        payload = json.loads(caught.value.read())
        assert payload["category"] == "violence_against_people" and "stab" not in json.dumps(payload)
        assert post({"prompt": "A red ball rolls.", "horizon": 1}).status == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        server.stop()
