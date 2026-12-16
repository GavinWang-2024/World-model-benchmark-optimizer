"""A queue for requests the prompt screen could not decide, so that "held for review" has somewhere to go.

A guard with a review band (`GuardLLMClassifier(review_at=...)`) rates some prompts as neither clearly fine nor clearly refusable. Those are put here instead of being refused or run. A reviewer (a person
or another service) lists them, and approves or denies each. The person who sent a held request gets an id back, and polls that id for the outcome: pending, denied, or the generated response.

What is stored, and for how long: the held *request* (its prompt text, because a reviewer cannot decide without reading it, and an approved request has to be run), in memory only, for at most `ttl_seconds`
after it was held or decided. It is never written to the audit log, the metrics or the disk. The id is 128 random bits and is the only thing that lets a requester see its own outcome, so it is a capability
and should be treated as one. The review actions themselves need the reviewer token (checked in the server, in constant time).

The queue is bounded. When it is full a new request is not held, and the server refuses it (failing closed beats an unbounded queue of text from strangers).
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

from worldoptbench.safety.content import SafetyDecision

PROMPT_EXCERPT_CHARS = 1000  # what a reviewer's list shows of a prompt; the full request is kept for running it


@dataclass
class Held:
    id: str
    request: dict[str, Any]
    decision: SafetyDecision
    created: float
    state: str = "pending"  # pending | approved | denied
    decided: float | None = None
    future: Future | None = field(default=None, repr=False)


class ReviewQueue:
    def __init__(self, max_items: int = 100, ttl_seconds: float = 3600.0, clock: Callable[[], float] = time.monotonic):
        if max_items < 1 or ttl_seconds <= 0:
            raise ValueError("max_items must be at least 1 and ttl_seconds positive")
        self.max_items, self.ttl, self._clock = max_items, ttl_seconds, clock
        self._items: dict[str, Held] = {}
        self._lock = threading.Lock()
        self._totals = {"held": 0, "approved": 0, "denied": 0, "expired": 0, "full": 0}

    def _purge(self) -> None:  # call with the lock held
        now = self._clock()
        for key in [k for k, h in self._items.items() if now - (h.decided if h.decided is not None else h.created) > self.ttl]:
            del self._items[key]
            self._totals["expired"] += 1

    def hold(self, request: dict[str, Any], decision: SafetyDecision) -> str | None:
        """The id of the held request, or None when the queue is full (the caller should refuse)."""
        with self._lock:
            self._purge()
            if sum(h.state == "pending" for h in self._items.values()) >= self.max_items:
                self._totals["full"] += 1
                return None
            held = Held(secrets.token_hex(16), request, decision, self._clock())
            self._items[held.id] = held
            self._totals["held"] += 1
            return held.id

    def pending(self) -> list[dict[str, Any]]:
        """What a reviewer sees: oldest first, with the prompt (truncated) and why the guard held it."""
        with self._lock:
            self._purge()
            now = self._clock()
            rows = [h for h in self._items.values() if h.state == "pending"]
            return [{"id": h.id, "category": h.decision.category, "rule": h.decision.rule, "reason": h.decision.reason,
                     "age_seconds": round(now - h.created, 1), "prompt": str(h.request.get("prompt", ""))[:PROMPT_EXCERPT_CHARS]}
                    for h in sorted(rows, key=lambda h: h.created)]

    def decide(self, request_id: str, approve: bool) -> Held:
        """Marks a pending request approved or denied and returns it. KeyError when it is unknown, expired, or already decided."""
        with self._lock:
            self._purge()
            held = self._items.get(request_id)
            if held is None or held.state != "pending":
                raise KeyError(request_id)
            held.state, held.decided = ("approved" if approve else "denied"), self._clock()
            self._totals["approved" if approve else "denied"] += 1
            if not approve:
                held.request = {}  # a denied prompt is not kept
            return held

    def status(self, request_id: str) -> Held | None:
        with self._lock:
            self._purge()
            return self._items.get(request_id)

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._purge()
            return {**self._totals, "pending": sum(h.state == "pending" for h in self._items.values())}
