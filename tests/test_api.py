"""The FastAPI front end: same behaviour and status codes as the standard-library server, with a fake model."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from tests.test_serve import FakeModel
from worldoptbench.api import create_app
from worldoptbench.safety import SafetyPolicy
from worldoptbench.serve import WorldModelServer


@pytest.fixture()
def client():
    server = WorldModelServer(FakeModel(), safety=SafetyPolicy()).start()
    with TestClient(create_app(server)) as c:
        yield c
    server.stop()


def test_generate_returns_frames_and_a_profile(client):
    r = client.post("/generate", json={"prompt": "A red ball rolls.", "horizon": 1, "seed": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["num_frames"] == 3 and body["cached"] is False and "stack" in body


def test_a_refused_prompt_is_422_without_the_prompt(client):
    r = client.post("/generate", json={"prompt": "A man stabs a woman.", "horizon": 1})
    assert r.status_code == 422
    assert r.json()["category"] == "violence_against_people" and "stab" not in r.text


def test_validation_errors_are_400_not_422(client):
    assert client.post("/generate", json={"prompt": "ok", "horizon": -1}).status_code == 400
    assert client.post("/generate", json={"prompt": "ok", "bogus": 1}).status_code == 400  # unknown field
    assert client.post("/generate", json={"prompt": "ok", "format": "gif"}).status_code == 400


def test_model_errors_are_reported(client):
    assert client.post("/generate", json={"prompt": "boom", "horizon": 1}).status_code == 500


def test_info_profile_health_and_metrics(client):
    client.post("/generate", json={"prompt": "A red ball rolls.", "horizon": 1})
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/info").json()["model"] == "fake"
    assert client.get("/profile").json()["requests"] == 1
    metrics = client.get("/metrics")
    assert metrics.status_code == 200 and "worldserve_requests_total" in metrics.text
    assert "/generate" in client.get("/openapi.json").json()["paths"]


def test_a_request_held_for_review_is_202_not_422():
    from worldoptbench.safety import SafetyPolicy
    from worldoptbench.safety.learned import GuardLLMClassifier

    guard = GuardLLMClassifier("m", {"harm": "harmful_content"}, threshold=0.97, review_at=0.7, prob_fn=lambda t, r: 0.8 if t == "held" else 0.0)
    server = WorldModelServer(FakeModel(), safety=SafetyPolicy(rules=[], classifier=guard, backend="python"), review_token="a-long-enough-token").start()
    with TestClient(create_app(server)) as c:
        r = c.post("/generate", json={"prompt": "held", "horizon": 1})
        assert r.status_code == 202 and r.json()["status"] == "held_for_review" and r.json()["id"]
        assert c.post("/generate", json={"prompt": "fine", "horizon": 1}).status_code == 200
    server.stop()
