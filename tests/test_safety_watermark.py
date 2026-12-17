"""The server-side watermark: the message, the fail-closed behaviour, and the worker protocol (with a stand-in worker, not Video Seal)."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest

from tests.test_serve import FakeModel, _server
from worldoptbench.safety import SafetyRefusal
from worldoptbench.safety.watermark import (
    N_BITS,
    VideoSealWatermarker,
    WatermarkError,
    message_bits,
)

FAKE = textwrap.dedent("""
    import json, sys, tempfile
    import numpy as np
    print('@@{"ready": true}', flush=True)
    mode = sys.argv[1]
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("quit"):
            break
        video = np.load(req["path"])
        if mode == "crash":
            sys.exit(3)
        if req["op"] == "embed":
            out = video.copy()
            out[..., 0] = np.where(np.array(req["bits"])[: out.shape[2]][None, None, :] == 1, 255, 0)[:, :, : out.shape[2]] if mode == "stamp" else out[..., 0]
            if mode == "wrongshape":
                out = out[:1]
            with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as h:
                np.save(h, out)
            print("@@" + json.dumps({"out": h.name}), flush=True)
        else:
            bits = req.get("bits")
            print("@@" + json.dumps({"bits": [1.0 if (i % 3) else -1.0 for i in range(256)]}), flush=True)
""")


def _marker(tmp_path, mode="ok", **kw):
    script = tmp_path / "w.py"
    script.write_text(FAKE, encoding="utf-8")
    return VideoSealWatermarker(sys.executable, "card", b"k" * 16, command=[sys.executable, str(script), mode], start_timeout=30, timeout=30, **kw)


def frames(n=4):
    return [np.full((8, 8, 3), 50 + i, dtype=np.uint8) for i in range(n)]


def test_the_message_comes_from_the_key_and_is_stable():
    a, b = message_bits(b"secret-one"), message_bits(b"secret-two")
    assert a.shape == (N_BITS,) and set(np.unique(a)) <= {0, 1}
    assert (message_bits(b"secret-one") == a).all() and (a != b).any()
    assert 90 < a.sum() < 166  # roughly balanced
    assert message_bits(b"secret-one", 512).shape == (512,) and (message_bits(b"secret-one", 512)[:256] == a).all()
    with pytest.raises(ValueError):
        message_bits(b"")


def test_the_worker_returns_frames_of_the_same_shape_and_a_reading_is_compared_with_the_servers_message(tmp_path):
    marker = _marker(tmp_path)
    try:
        out = marker(frames(), None)
        assert len(out) == 4 and out[0].shape == (8, 8, 3) and out[0].dtype == np.uint8
        accuracy = marker.detect(frames())
        assert 0.0 <= accuracy <= 1.0  # the stand-in worker reads a fixed pattern: a number, compared bit by bit
    finally:
        marker.close()


def test_failures_raise_watermarkerror_so_the_caller_can_refuse(tmp_path):
    for mode in ("crash", "wrongshape"):
        marker = _marker(tmp_path, mode)
        try:
            with pytest.raises(WatermarkError):
                marker(frames(), None)
        finally:
            marker.close()
    marker = _marker(tmp_path)
    try:
        with pytest.raises(WatermarkError, match="uint8"):
            marker([np.zeros((8, 8, 3), dtype=np.float32)], None)
        with pytest.raises(WatermarkError):
            marker([], None)
    finally:
        marker.close()


def test_the_server_marks_what_it_returns_and_signs_the_marked_frames(tmp_path):
    marker = _marker(tmp_path, "stamp")
    server = _server(FakeModel(), watermarker=marker, provenance_key=b"p" * 16)
    try:
        response = server.generate({"prompt": "a harmless prompt", "horizon": 2})
        assert response["watermark"] == {"scheme": "videoseal-1.0", "bits": 256}
        assert "provenance" in response
    finally:
        server.stop()


def test_a_failing_watermarker_refuses_the_response_and_stopping_closes_the_worker(tmp_path):
    marker = _marker(tmp_path, "crash")
    server = _server(FakeModel(), watermarker=marker)
    try:
        with pytest.raises(SafetyRefusal) as caught:
            server.generate({"prompt": "a harmless prompt", "horizon": 2})
        assert caught.value.decision.rule == "watermark-error" and caught.value.decision.category == "provenance"
        assert server.profile()["safety"]["refused"] == 1  # counted, not silent
    finally:
        server.stop()
    assert marker._proc is None
