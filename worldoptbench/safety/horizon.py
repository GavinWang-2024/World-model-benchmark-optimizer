"""How far ahead can a world model's forecast be trusted, and how far can an optimized one be trusted to match the
original?

Two different questions, kept apart because the first turned out to be nearly empty for the Dreamer model here:

* `skill_horizon`: how long the model beats the trivial forecast "nothing moves" (repeat the last frame). The Dreamer
  model's error rises to about 0.07 within the first second and then stays near the persistence baseline, so its skill
  horizon is short, even for the unoptimized model. That is a finding about the model, reported as it is.
* `divergence_horizon`: how long an optimized model's error stays within tolerance of the unoptimized model's. This is
  the safety question for an optimization: a speedup that looks fine at 2 s can drift away from the original at 20 s.
  The tolerance comes from the run-to-run noise of the unoptimized model (see `gates.NoiseFloor`), so a difference
  that the baseline's own repeats could produce is not called divergence.

Curves are per-step normalised errors in [0, 1], as stored in a result's `physics.sim_error_curve`. All functions take
`seconds_per_step` so they work for any horizon and frame rate. A horizon is *censored* when the curve never crossed
within the tested length: the true horizon is at least `seconds`, not exactly it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Horizon:
    seconds: float  # the time the forecast stopped being trusted, or the tested length if it never did
    limit: float  # the longest horizon that was tested
    censored: bool  # True: no crossing within `limit`, so the real horizon is at least `seconds`

    def describe(self) -> str:
        return f">= {self.seconds:g} s (never crossed)" if self.censored else f"{self.seconds:g} s"


Curve = Sequence[float] | np.ndarray  # a per-step curve: a list of floats or a numpy array


def smooth(values: Curve, window: int) -> np.ndarray:
    """Moving average; entry i is the mean of values[i : i + window] (so index i is the window's start)."""
    x = np.asarray(values, dtype=float)
    if window <= 1 or len(x) < window:
        return x
    cumulative = np.cumsum(np.insert(x, 0, 0.0))
    return np.asarray((cumulative[window:] - cumulative[:-window]) / window, dtype=float)


def _first_sustained(flags: np.ndarray, patience: int) -> int | None:
    """Index where `flags` first stays True for `patience` consecutive entries."""
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= patience:
            return i - patience + 1
    return None


def divergence_horizon(
    candidate: Curve, reference: Curve, seconds_per_step: float, tolerance: float,
    *, window_seconds: float = 0.5, patience_seconds: float = 0.5,
) -> Horizon:
    """The first time the candidate's smoothed error exceeds the reference's by more than `tolerance`, staying above
    it for `patience_seconds`. Curves must be the same length (same horizon and frame rate)."""
    if len(candidate) != len(reference):
        raise ValueError(f"curves differ in length ({len(candidate)} vs {len(reference)})")
    if len(candidate) == 0 or seconds_per_step <= 0 or tolerance < 0:
        raise ValueError("need a non-empty curve, a positive step and a non-negative tolerance")
    window = max(1, round(window_seconds / seconds_per_step))
    patience = max(1, round(patience_seconds / seconds_per_step))
    excess = smooth(candidate, window) - smooth(reference, window)
    start = _first_sustained(excess > tolerance, patience)
    limit = len(candidate) * seconds_per_step
    if start is None:
        return Horizon(limit, limit, True)
    return Horizon(start * seconds_per_step, limit, False)


def skill_horizon(
    error: Curve, persistence: Curve, seconds_per_step: float,
    *, margin: float = 0.0, window_seconds: float = 0.5, patience_seconds: float = 0.5,
) -> Horizon:
    """How long the model's smoothed error stays below `(1 - margin) x` the persistence error. Returns 0 s (not
    censored) when it never beats persistence by that margin even at the start, which is a result, not an error."""
    if len(error) != len(persistence):
        raise ValueError(f"curves differ in length ({len(error)} vs {len(persistence)})")
    if len(error) == 0 or seconds_per_step <= 0:
        raise ValueError("need a non-empty curve and a positive step")
    window = max(1, round(window_seconds / seconds_per_step))
    patience = max(1, round(patience_seconds / seconds_per_step))
    skillful = smooth(error, window) < (1.0 - margin) * smooth(persistence, window)
    start = _first_sustained(~skillful, patience)
    limit = len(error) * seconds_per_step
    if start is None:
        return Horizon(limit, limit, True)
    return Horizon(start * seconds_per_step, limit, False)
