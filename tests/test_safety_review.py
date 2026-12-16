"""The review queue for held requests: the queue itself, and the flow through the server over HTTP and FastAPI."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from tests.test_serve import FakeModel
from worldoptbench.safety import SafetyDecision, SafetyPolicy
from worldoptbench.safety.learned import GuardLLMClassifier
from worldoptbench.safety.review import ReviewQueue
from worldoptbench.serve import WorldModelServer, make_http_server

HELD = SafetyDecision(False, "harmful_content", "guard:harm", "held", review=True)
TOKEN = "a-long-enough-token"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_a_held_request_is_listed_with_its_prompt_and_can_be_decided_once():
    queue = ReviewQueue()
    request_id = queue.hold({"prompt": "a prompt that needs a decision"}, HELD)
    [row] = queue.pending()
    assert row["id"] == request_id and row["prompt"] == "a prompt that needs a decision" and row["rule"] == "guard:harm"
    held = queue.decide(request_id, approve=True)
    assert held.state == "approved" and held.request == {"prompt": "a prompt that needs a decision"}
    assert queue.pending() == []
    with pytest.raises(KeyError):  # a decision is final
        queue.decide(request_id, approve=False)
    with pytest.raises(KeyError):
        queue.decide("no-such-id", approve=True)


def test_a_denied_prompt_is_not_kept_and_ids_are_unguessable():
    queue = ReviewQueue()
    ids = {queue.hold({"prompt": f"p{i}"}, HELD) for i in range(20)}
    assert len(ids) == 20 and all(len(i) == 32 for i in ids)
    request_id = next(iter(ids))
    assert queue.decide(request_id, approve=False).request == {}


def test_the_queue_is_bounded_and_entries_expire():
    clock = Clock()
    queue = ReviewQueue(max_items=2, ttl_seconds=100, clock=clock)
    first = queue.hold({"prompt": "a"}, HELD)
    assert queue.hold({"prompt": "b"}, HELD) is not None
    assert queue.hold({"prompt": "c"}, HELD) is None  # full: the caller must refuse
    clock.now = 101
    assert queue.pending() == [] and queue.status(first) is None
    assert queue.hold({"prompt": "d"}, HELD) is not None  # room again
    stats = queue.stats()
    assert stats["expired"] == 2 and stats["full"] == 1 and stats["held"] == 3
    with pytest.raises(ValueError):
        ReviewQueue(max_items=0)


def _guarded_server(**kwargs):
    guard = GuardLLMClassifier("m", {"harm": "harmful_content"}, threshold=0.97, review_at=0.7,
                               prob_fn=lambda text, risk: {"held prompt": 0.8, "refused prompt": 0.99}.get(text, 0.0))
    return WorldModelServer(FakeModel(), safety=SafetyPolicy(rules=[], classifier=guard, backend="python"), **kwargs).start()


def test_without_a_reviewer_a_held_request_is_refused_not_parked():
    from worldoptbench.safety import SafetyRefusal

    server = _guarded_server()
    try:
        with pytest.raises(SafetyRefusal) as caught:
            server.submit({"prompt": "held prompt", "horizon": 1})
        assert caught.value.review_id is None and not caught.value.decision.review
        assert "no reviewer" in caught.value.decision.reason
        assert server.profile()["review"] is None and server.profile()["safety"]["refused"] == 1
        with pytest.raises(LookupError):
            server.review_pending(TOKEN)
    finally:
        server.stop()


def test_a_full_queue_refuses_new_held_requests():
    from worldoptbench.safety import SafetyRefusal

    server = _guarded_server(review_token=TOKEN, review_max=1)
    try:
        with pytest.raises(SafetyRefusal) as first:
            server.submit({"prompt": "held prompt", "horizon": 1})
        assert first.value.review_id
        with pytest.raises(SafetyRefusal) as second:
            server.submit({"prompt": "held prompt", "horizon": 1})
        assert second.value.review_id is None and "queue is full" in second.value.decision.reason
    finally:
        server.stop()


def test_the_token_is_required_and_must_be_long_enough():
    with pytest.raises(ValueError, match="16 characters"):
        _guarded_server(review_token="short")
    server = _guarded_server(review_token=TOKEN)
    try:
        for bad in (None, "", "wrong-token-wrong-token"):
            with pytest.raises(PermissionError):
                server.review_pending(bad)
            with pytest.raises(PermissionError):
                server.review_decide(bad, "x", True)
    finally:
        server.stop()


def _call(base, method, path, token=None, body=None):
    headers = {"X-Review-Token": token} if token else {}
    request = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None), method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_the_whole_flow_over_http_hold_list_approve_poll_and_deny():
    server = _guarded_server(review_token=TOKEN)
    httpd = make_http_server(server, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        status, held = _call(base, "POST", "/generate", body={"prompt": "held prompt", "horizon": 1})
        assert status == 202 and held["status"] == "held_for_review"
        request_id = held["id"]
        assert _call(base, "GET", f"/held/{request_id}") == (200, {"status": "pending"})
        assert len(server._queue.queue) == 0 and server._review.stats()["pending"] == 1  # nothing ran yet

        assert _call(base, "GET", "/review")[0] == 403  # no token
        assert _call(base, "GET", "/review", token="the-wrong-token-here")[0] == 403
        assert _call(base, "POST", f"/review/{request_id}/approve")[0] == 403
        status, listing = _call(base, "GET", "/review", token=TOKEN)
        assert status == 200 and [row["prompt"] for row in listing["pending"]] == ["held prompt"]

        assert _call(base, "POST", f"/review/{request_id}/approve", token=TOKEN) == (200, {"id": request_id, "status": "approved"})
        assert _call(base, "POST", f"/review/{request_id}/approve", token=TOKEN)[0] == 404  # already decided
        for _ in range(100):
            _, result = _call(base, "GET", f"/held/{request_id}")
            if result["status"] != "running":
                break
            threading.Event().wait(0.05)
        assert result["status"] == "done" and result["num_frames"] > 0  # the sender gets the generated response

        _, second = _call(base, "POST", "/generate", body={"prompt": "held prompt", "horizon": 1})
        assert _call(base, "POST", f"/review/{second['id']}/deny", token=TOKEN) == (200, {"id": second["id"], "status": "denied"})
        assert _call(base, "GET", f"/held/{second['id']}") == (200, {"status": "denied"})
        assert _call(base, "GET", "/held/not-an-id")[0] == 404
        assert _call(base, "POST", f"/review/{second['id']}/maybe", token=TOKEN)[0] == 404
        stats = server.profile()["review"]
        assert (stats["held"], stats["approved"], stats["denied"], stats["pending"]) == (2, 1, 1, 0)
    finally:
        httpd.shutdown()
        httpd.server_close()
        server.stop()


def test_the_same_flow_through_fastapi():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from worldoptbench.api import create_app

    server = _guarded_server(review_token=TOKEN)
    try:
        with TestClient(create_app(server)) as client:
            held = client.post("/generate", json={"prompt": "held prompt", "horizon": 1})
            assert held.status_code == 202
            request_id = held.json()["id"]
            assert client.get("/review").status_code == 403
            assert client.get("/review", headers={"X-Review-Token": TOKEN}).json()["pending"][0]["id"] == request_id
            assert client.post(f"/review/{request_id}/approve", headers={"X-Review-Token": "nope-nope-nope-nope"}).status_code == 403
            assert client.post(f"/review/{request_id}/approve", headers={"X-Review-Token": TOKEN}).json()["status"] == "approved"
            for _ in range(100):
                result = client.get(f"/held/{request_id}").json()
                if result["status"] != "running":
                    break
                threading.Event().wait(0.05)
            assert result["status"] == "done"
            assert client.get("/held/unknown").status_code == 404
            assert client.post(f"/review/{request_id}/maybe", headers={"X-Review-Token": TOKEN}).status_code == 404
    finally:
        server.stop()


def test_an_approved_request_still_goes_through_the_output_screen():
    from worldoptbench.safety import SafetyRefusal

    server = _guarded_server(review_token=TOKEN, output_screen=lambda frames, request: SafetyDecision(False, "harmful_content", "output", "frames refused"))
    try:
        with pytest.raises(SafetyRefusal) as caught:
            server.submit({"prompt": "held prompt", "horizon": 1})
        server.review_decide(TOKEN, caught.value.review_id, True)
        for _ in range(100):
            status = server.held_status(caught.value.review_id)
            if status["status"] != "running":
                break
            threading.Event().wait(0.05)
        assert status["status"] == "failed" and "refused" in status["error"]
    finally:
        server.stop()
