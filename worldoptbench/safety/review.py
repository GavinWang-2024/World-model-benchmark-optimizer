"""A queue for requests the prompt screen could not decide, so that "held for review" has somewhere to go.

A guard with a review band (`GuardLLMClassifier(review_at=...)`) rates some prompts as neither clearly fine nor clearly refusable. Those are put here instead of being refused or run. A reviewer (a person
or another service) lists them, and approves or denies each. The person who sent a held request gets an id back, and polls that id for the outcome: pending, denied, or the generated response.

What is stored, and for how long: the held *request* (its prompt text, because a reviewer cannot decide without reading it, and an approved request has to be run), in memory, for at most `ttl_seconds`
after it was held or decided. It is never written to the audit log or the metrics. By default it is not written to disk either. With `store=<path>` the **pending** requests (and only those) are kept in
a file that is rewritten whenever the queue changes, so a restart does not lose the requests a reviewer has not got to yet: that puts prompt text from strangers on disk, so the file is created readable
by its owner only and a request leaves it as soon as it is decided or expires. An approved request's generated response is never stored: if the server restarts after approval, the sender's id is simply unknown. The id is 128 random bits and is the only thing that lets a requester see its own outcome, so it is a capability
and should be treated as one. The review actions themselves need the reviewer token (checked in the server, in constant time).

The queue is bounded. When it is full a new request is not held, and the server refuses it (failing closed beats an unbounded queue of text from strangers).
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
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
    def __init__(self, max_items: int = 100, ttl_seconds: float = 3600.0, clock: Callable[[], float] = time.monotonic,
                 store: Path | None = None, wall_clock: Callable[[], float] = time.time):
        if max_items < 1 or ttl_seconds <= 0:
            raise ValueError("max_items must be at least 1 and ttl_seconds positive")
        self.max_items, self.ttl, self._clock, self._wall = max_items, ttl_seconds, clock, wall_clock
        self._store = Path(store) if store is not None else None
        self._items: dict[str, Held] = {}
        self._lock = threading.Lock()
        self._totals = {"held": 0, "approved": 0, "denied": 0, "expired": 0, "full": 0, "restored": 0, "store_unreadable": 0}
        if self._store is not None:
            self._load()

    # -- the optional file: pending requests only --

    def _load(self) -> None:
        assert self._store is not None
        if not self._store.exists():
            return
        try:
            rows = json.loads(self._store.read_text(encoding="utf-8"))
            now_wall, now = self._wall(), self._clock()
            for row in rows:
                age = now_wall - float(row["created_wall"])
                if age > self.ttl:
                    self._totals["expired"] += 1
                    continue
                decision = SafetyDecision(**row["decision"])
                self._items[row["id"]] = Held(row["id"], dict(row["request"]), decision, now - max(age, 0.0))
                self._totals["restored"] += 1
        except (OSError, ValueError, KeyError, TypeError):
            # an unreadable file is set aside, not deleted (someone may want to look at it), and the queue starts empty; the senders of those requests will find their ids unknown
            self._items.clear()
            self._totals["store_unreadable"] += 1
            with contextlib.suppress(OSError):
                os.replace(self._store, self._store.with_suffix(self._store.suffix + ".unreadable"))
        self._save()

    def _save(self) -> None:  # call with the lock held
        if self._store is None:
            return
        now_wall, now = self._wall(), self._clock()
        rows = [{"id": h.id, "request": h.request, "decision": h.decision.as_dict(), "created_wall": now_wall - (now - h.created)}
                for h in self._items.values() if h.state == "pending"]
        tmp = self._store.with_suffix(self._store.suffix + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # owner only: it holds prompt text
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(rows, handle)
        os.replace(tmp, self._store)

    def _purge(self) -> None:  # call with the lock held
        now = self._clock()
        stale = [k for k, h in self._items.items() if now - (h.decided if h.decided is not None else h.created) > self.ttl]
        for key in stale:
            del self._items[key]
            self._totals["expired"] += 1
        if stale:
            self._save()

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
            self._save()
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
            self._save()
            return held

    def status(self, request_id: str) -> Held | None:
        with self._lock:
            self._purge()
            return self._items.get(request_id)

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._purge()
            return {**self._totals, "pending": sum(h.state == "pending" for h in self._items.values())}
