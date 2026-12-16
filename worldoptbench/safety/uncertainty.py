"""Uncertainty and out-of-distribution detection: knowing when the model is guessing.

A world model predicts confidently whatever it is shown, including inputs unlike anything it was trained on, so a
prediction needs a second number saying how far to believe it. Two signals, both usable without retraining:

* **Novelty** (`LatentNovelty`): is this state far from the states the model was trained on? Fit a Gaussian to feature
  vectors from in-distribution data (for Dreamer, the recurrent `deter` state or the latent features that
  `generate_latents` returns) and score new states by their Mahalanobis distance. The alarm threshold is taken from
  *held-out* in-distribution data, not the data the Gaussian was fit to (whose distances are optimistically small).
* **Disagreement** (`prediction_disagreement`, `sampling_disagreement`): do several predictions of the same future agree?
  Disagreement across the members of an ensemble, or across different latent-sampling seeds of one stochastic model like
  Dreamer, is a cheap uncertainty estimate that needs no extra model.

A signal is worth only what it predicts. `informativeness` measures whether uncertainty rises where the error does
(a rank correlation over the rollout), and `trust_horizon` turns an uncertainty curve into "believe this forecast for N seconds".
Neither can be assumed: a disagreement signal that does not track error gives false confidence, so check it on data with known
error before relying on it. Nothing here has been validated on a trained model beyond the tests, which use data with known
structure.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from worldoptbench.safety.horizon import Horizon, _first_sustained


class LatentNovelty:
    """Mahalanobis novelty of feature vectors against an in-distribution reference.

    `distance(x)` is sqrt(mahalanobis^2 / d), about 1 for a point drawn from the fitted Gaussian whatever its dimension, so
    scores are comparable across feature sizes. `ratio(x)` divides by the threshold: above 1 is flagged as novel.
    `shrinkage` blends the sample covariance toward a scaled identity, which keeps it invertible when there are fewer reference
    vectors than dimensions (the usual case for a 512-dimensional recurrent state).
    """

    def __init__(self, shrinkage: float = 0.1, quantile: float = 0.99):
        if not 0.0 <= shrinkage <= 1.0 or not 0.5 <= quantile < 1.0:
            raise ValueError("shrinkage must be in [0, 1] and quantile in [0.5, 1)")
        self.shrinkage, self.quantile = shrinkage, quantile
        self.mean: np.ndarray | None = None
        self._precision: np.ndarray | None = None
        self.threshold: float | None = None
        self.n_fit = 0
        self.n_calibration = 0

    def fit(self, reference: Any, calibration: Any | None = None) -> LatentNovelty:
        """Fit on `reference` (n, d). `calibration` (m, d) sets the threshold; when omitted the last 25% of `reference` is held
        out for it, so the threshold is never computed from the data the Gaussian saw."""
        x = np.asarray(reference, dtype=float)
        if x.ndim != 2 or len(x) < 8:
            raise ValueError("reference must be (n, d) with at least 8 rows")
        if calibration is None:
            cut = int(len(x) * 0.75)
            x, calibration = x[:cut], x[cut:]
        cal = np.asarray(calibration, dtype=float)
        if cal.ndim != 2 or cal.shape[1] != x.shape[1] or len(cal) < 2:
            raise ValueError("calibration must be (m, d) with m >= 2 and the same d")
        d = x.shape[1]
        self.mean = x.mean(axis=0)
        centred = x - self.mean
        cov = centred.T @ centred / max(len(x) - 1, 1)
        target = np.trace(cov) / d * np.eye(d)
        cov = (1.0 - self.shrinkage) * cov + self.shrinkage * target
        self._precision = np.linalg.pinv(cov + 1e-12 * np.eye(d))
        self.n_fit, self.n_calibration = len(x), len(cal)
        self.threshold = float(np.quantile(self.distance(cal), self.quantile))
        return self

    def _check(self, need_threshold: bool = False) -> None:
        if self.mean is None or self._precision is None or (need_threshold and self.threshold is None):
            raise RuntimeError("call fit() first")

    def distance(self, features: Any) -> np.ndarray:
        self._check()
        assert self.mean is not None and self._precision is not None
        x = np.atleast_2d(np.asarray(features, dtype=float))
        if x.shape[1] != self.mean.shape[0]:
            raise ValueError(f"expected {self.mean.shape[0]} features, got {x.shape[1]}")
        x = x - self.mean
        return np.asarray(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", x, self._precision, x), 0.0) / x.shape[1]))

    def ratio(self, features: Any) -> np.ndarray:
        self._check(need_threshold=True)
        assert self.threshold is not None
        return np.asarray(self.distance(features) / max(self.threshold, 1e-12))

    def flag(self, features: Any) -> np.ndarray:
        """True where a state is further out than `quantile` of the held-out in-distribution data."""
        return np.asarray(self.ratio(features) > 1.0)


def prediction_disagreement(predictions: Any) -> np.ndarray:
    """Per-step disagreement among K predictions of the same future: the standard deviation across members, averaged over
    everything that is not the member or the step axis. `predictions` is (K, steps, ...)."""
    p = np.asarray(predictions, dtype=float)
    if p.ndim < 2 or p.shape[0] < 2:
        raise ValueError("need at least two predictions, shaped (K, steps, ...)")
    spread = p.std(axis=0, ddof=1)
    return np.asarray(spread.reshape(spread.shape[0], -1).mean(axis=1))


def sampling_disagreement(generate: Callable[..., Sequence[Any]], seeds: Sequence[int], **request: Any) -> np.ndarray:
    """Disagreement of one stochastic model with itself: run `generate(seed=s, **request)` for each seed and measure how the
    returned frame sequences differ step by step (in [0, 1] for uint8 frames). Needs a model whose seed changes the draw
    (Dreamer's latent sampling does; a deterministic model gives zero)."""
    runs = []
    for s in seeds:
        frames = generate(seed=s, **request)
        a = np.stack([np.asarray(f, dtype=float) for f in frames])
        runs.append(a / 255.0 if a.max() > 1.5 else a)
    return prediction_disagreement(np.stack(runs))


def ensemble_disagreement(generators: Sequence[Callable[..., Sequence[Any]]], seeds: Sequence[int] = (0,), **request: Any) -> np.ndarray:
    """Disagreement between *different models* (for example checkpoints trained from different seeds) on the same request. For each seed,
    every model generates `generate(seed=s, **request)`; the spread across models is measured step by step, then averaged over the seeds
    (so sampling noise in each model is averaged down and what remains is mostly between-model disagreement). Where independently trained
    models disagree is where the data did not pin the dynamics down, which is a different signal from one model disagreeing with itself."""
    if len(generators) < 2:
        raise ValueError("an ensemble needs at least two models")
    per_seed = []
    for s in seeds:
        runs = []
        for generate in generators:
            a = np.stack([np.asarray(f, dtype=float) for f in generate(seed=s, **request)])
            runs.append(a / 255.0 if a.max() > 1.5 else a)
        per_seed.append(prediction_disagreement(np.stack(runs)))
    return np.asarray(np.mean(per_seed, axis=0))


@dataclass
class Informativeness:
    spearman: float | None
    n: int
    informative: bool  # uncertainty rises with error (spearman >= min_correlation)

    def summary(self) -> str:
        rho = "n/a" if self.spearman is None else f"{self.spearman:+.2f}"
        return f"uncertainty vs error: spearman {rho} over {self.n} steps -> {'informative' if self.informative else 'NOT informative'}"


def informativeness(uncertainty: Sequence[float], error: Sequence[float], min_correlation: float = 0.3) -> Informativeness:
    """Does the uncertainty signal rise where the true error does? A rank correlation over a rollout's steps. A signal
    below `min_correlation` is reported as not informative: do not use it to decide how far to trust a forecast."""
    from scipy import stats

    u, e = np.asarray(uncertainty, dtype=float), np.asarray(error, dtype=float)
    if len(u) != len(e):
        raise ValueError(f"{len(u)} uncertainty values vs {len(e)} error values")
    if len(u) < 3 or np.ptp(u) == 0 or np.ptp(e) == 0:
        return Informativeness(None, len(u), False)
    rho = float(stats.spearmanr(u, e)[0])
    return Informativeness(rho, len(u), bool(rho >= min_correlation))


def trust_horizon(
    uncertainty: Sequence[float], threshold: float, seconds_per_step: float, *, patience_seconds: float = 0.25,
) -> Horizon:
    """How long a forecast can be believed: the first time the uncertainty stays above `threshold` for `patience_seconds`.
    Censored (never crossed) when it stays below throughout the rollout."""
    u = np.asarray(uncertainty, dtype=float)
    if len(u) == 0 or seconds_per_step <= 0:
        raise ValueError("need a non-empty curve and a positive step")
    patience = max(1, round(patience_seconds / seconds_per_step))
    start = _first_sustained(u > threshold, patience)
    limit = len(u) * seconds_per_step
    return Horizon(limit, limit, True) if start is None else Horizon(start * seconds_per_step, limit, False)
