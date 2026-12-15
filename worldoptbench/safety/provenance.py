"""Provenance for generated video: a signed manifest that says which model and optimization stack made these frames, and
that the frames have not been changed since.

    manifest = make_manifest(frames, key=SECRET, model="wan2.1", stack="cuda_graphs", prompt="a red ball", seed=0, fps=16)
    verify_manifest(frames, manifest, SECRET)          # VerifyResult(ok=True, ...)

`WorldModelServer(provenance_key=...)` attaches one to every response.

What it is and is not:

* It is a **tamper-evident record kept beside the frames**, in the spirit of content credentials. It binds a SHA-256 of the
  exact frame data to the model, stack, seed and time, under an HMAC-SHA256 signature.
* It is **not a watermark.** Nothing is hidden in the pixels, so it does not survive re-encoding (a lossy video codec, a
  resize, a screenshot changes the frames, and verification then reports the mismatch) or being dropped from a message.
  It proves "these exact frames came from this server" to someone who has the key and the original frames, and nothing more.
* **The key is shared**: HMAC is symmetric, so anyone who can verify can also forge. Public verification needs an asymmetric
  signature (for example Ed25519 or C2PA), which this does not provide.
* The prompt is stored only as a hash, so the manifest can travel with the video without carrying the request text.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

SCHEMA = "worldserve-provenance/1"


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    reason: str


def frames_digest(frames: Sequence[Any]) -> str:
    """SHA-256 over the frames in order, each contributing its shape, dtype and bytes (so reshaping or retyping changes it)."""
    h = hashlib.sha256()
    for frame in frames:
        a = np.ascontiguousarray(frame)
        h.update(f"{a.shape}|{a.dtype}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _canonical(body: Mapping[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()


def _sign(body: Mapping[str, Any], key: bytes) -> str:
    return hmac.new(key, _canonical(body), hashlib.sha256).hexdigest()


def make_manifest(
    frames: Sequence[Any], *, key: bytes, model: str, stack: str = "none", prompt: str | None = None,
    seed: int | None = None, fps: float | None = None, key_id: str = "default", created: float | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not key:
        raise ValueError("a non-empty signing key is required")
    body: dict[str, Any] = {
        "schema": SCHEMA,
        "generator": "worldserve",
        "model": model,
        "stack": stack,
        "prompt_sha256": None if prompt is None else hashlib.sha256(prompt.encode()).hexdigest(),
        "seed": seed,
        "fps": fps,
        "num_frames": len(frames),
        "frames_sha256": frames_digest(frames),
        "created": time.time() if created is None else created,
        "key_id": key_id,
    }
    if extra:
        body["extra"] = dict(extra)
    return {**body, "signature": _sign(body, key)}


def verify_manifest(frames: Sequence[Any], manifest: Mapping[str, Any], key: bytes) -> VerifyResult:
    """Check the signature first (the manifest itself was not edited, and the key is right), then that the frames match."""
    if manifest.get("schema") != SCHEMA:
        return VerifyResult(False, f"unknown schema {manifest.get('schema')!r}")
    signature = manifest.get("signature")
    body = {k: v for k, v in manifest.items() if k != "signature"}
    if not isinstance(signature, str) or not hmac.compare_digest(signature, _sign(body, key)):
        return VerifyResult(False, "signature does not match: the manifest was changed or the key is wrong")
    if len(frames) != body.get("num_frames"):
        return VerifyResult(False, f"frame count differs ({len(frames)} vs {body.get('num_frames')})")
    if frames_digest(frames) != body.get("frames_sha256"):
        return VerifyResult(False, "frames differ from the signed ones (edited, re-encoded or resized)")
    return VerifyResult(True, "signature and frames match")
