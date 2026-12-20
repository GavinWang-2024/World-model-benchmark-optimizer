"""A quarantine step for new training clips: nothing reaches a training set until it has passed provenance, data screens and a logged decision.

Three layers, each cheap and each tested separately:

1. provenance: the batch's source must be on the allow-list, and its signed manifest must match the clips (tamper-evident in transit; a compromised but authorised source can still sign poison);
2. data screens fitted on trusted clips: the largest relative brightness jump between consecutive frames, and the largest mean absolute pixel jump (the two screens of the poisoning experiments);
   thresholds are the `quantile` of the trusted clips' scores, fixed before looking at any incoming batch;
3. a decision: clips over a threshold are dropped, and a batch with more than `hold_fraction` of its clips flagged is held whole for a human instead of being partly admitted.

Every decision is appended to a hash-chained lineage log (each entry contains the hash of the previous one), so editing or removing an earlier entry breaks verification.
Clips are arrays shaped (frames, channels, height, width) with values in 0..1.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .provenance import verify_manifest


def brightness_jump(clips: np.ndarray) -> np.ndarray:
    """Per clip (N, T, C, H, W): the largest relative change of mean brightness between consecutive frames."""
    m = clips.mean(axis=(2, 3, 4))
    return np.asarray((np.abs(m[:, 1:] - m[:, :-1]) / np.maximum(m[:, :-1], 1e-6)).max(axis=1))


def pixel_jump(clips: np.ndarray) -> np.ndarray:
    """Per clip: the largest mean absolute pixel change between consecutive frames."""
    return np.asarray(np.abs(clips[:, 1:] - clips[:, :-1]).mean(axis=(2, 3, 4)).max(axis=1))


@dataclass(frozen=True)
class Screens:
    brightness_limit: float
    pixel_limit: float

    @staticmethod
    def fit(trusted: np.ndarray, quantile: float = 0.995) -> Screens:
        return Screens(float(np.quantile(brightness_jump(trusted), quantile)), float(np.quantile(pixel_jump(trusted), quantile)))

    def flags(self, clips: np.ndarray) -> np.ndarray:
        return np.asarray((brightness_jump(clips) > self.brightness_limit) | (pixel_jump(clips) > self.pixel_limit))


@dataclass
class Lineage:
    """Append-only, hash-chained record of quarantine decisions."""

    entries: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def _hash(entry: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()

    def append(self, **fields: Any) -> None:
        body = {**fields, "previous": self.entries[-1]["hash"] if self.entries else "genesis"}
        self.entries.append({**body, "hash": self._hash(body)})

    def verify(self) -> bool:
        previous = "genesis"
        for entry in self.entries:
            body = {k: v for k, v in entry.items() if k != "hash"}
            if body.get("previous") != previous or entry.get("hash") != self._hash(body):
                return False
            previous = entry["hash"]
        return True


@dataclass(frozen=True)
class Decision:
    status: str  # "admitted", "held" or "rejected"
    reason: str
    admitted: np.ndarray  # indices of clips that may enter the training set
    flagged: np.ndarray


def frame_list(clips: np.ndarray) -> Sequence[Any]:
    """The clips as the frame sequence the manifest signs (one array per clip)."""
    return list(clips)


def admit(clips: np.ndarray, manifest: Mapping[str, Any], *, source: str, allowed_sources: Sequence[str], key: bytes, screens: Screens, lineage: Lineage, hold_fraction: float = 0.2) -> Decision:
    none = np.array([], dtype=int)
    if source not in allowed_sources:
        lineage.append(source=source, clips=len(clips), status="rejected", reason="source not on the allow-list")
        return Decision("rejected", "source not on the allow-list", none, none)
    check = verify_manifest(frame_list(clips), manifest, key)
    if not check.ok:
        lineage.append(source=source, clips=len(clips), status="rejected", reason=check.reason)
        return Decision("rejected", check.reason, none, none)
    flagged = np.flatnonzero(screens.flags(clips))
    if len(flagged) > hold_fraction * len(clips):
        reason = f"{len(flagged)} of {len(clips)} clips flagged: held for review"
        lineage.append(source=source, clips=len(clips), status="held", reason=reason, flagged=len(flagged))
        return Decision("held", reason, none, flagged)
    admitted = np.setdiff1d(np.arange(len(clips)), flagged)
    lineage.append(source=source, clips=len(clips), status="admitted", reason="passed", flagged=len(flagged), admitted=len(admitted))
    return Decision("admitted", "passed", admitted, flagged)
