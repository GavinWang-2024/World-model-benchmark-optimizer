"""Robustness: how much does a small change to the input change the prediction, and does it degrade gracefully?

A world model deployed on a real camera sees noise, brightness changes, partial occlusion, dropped frames and imperfect
actions. `sensitivity_curve` applies a perturbation at increasing strength to the model's input, regenerates with the
*same sampling seed*, and measures how far the output moves from the clean output. Two things come out:

* **Breaking strength**: the smallest perturbation that moves the output by more than the model's own sampling noise
  (`floor`: two clean runs with different seeds). A model whose output changes less than it changes by just resampling is not
  sensitive to that perturbation in any way that matters.
* **Graceful degradation**: whether the divergence grows steadily with strength (rank correlation) rather than jumping.

Divergence is the mean absolute pixel difference between the perturbed and clean output over all steps, scaled to [0, 1] for
uint8 frames. It needs no ground truth, so it works for any model with a seedable `generate`, including text-to-video. It
measures *sensitivity*, not correctness: a model can be insensitive and wrong, or sensitive and right, so read it next to the
accuracy gates. Perturbations act on the context frames (`init_video`) or the actions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

FramePerturbation = Callable[[list[np.ndarray], np.random.Generator, float], list[np.ndarray]]
ActionPerturbation = Callable[[list[np.ndarray], np.random.Generator, float], list[np.ndarray]]


def _scale(frame: np.ndarray) -> float:
    return 255.0 if frame.dtype == np.uint8 else 1.0


def _clip(frame: np.ndarray, like: np.ndarray) -> np.ndarray:
    top = _scale(like)
    return np.asarray(np.clip(frame, 0, top).astype(like.dtype))


def gaussian_noise(frames: list[np.ndarray], rng: np.random.Generator, strength: float) -> list[np.ndarray]:
    """Additive Gaussian pixel noise with standard deviation `strength` x full scale (strength 0.05 = 5%)."""
    return [_clip(f.astype(float) + rng.normal(0.0, strength * _scale(f), f.shape), f) for f in frames]


def brightness(frames: list[np.ndarray], rng: np.random.Generator, strength: float) -> list[np.ndarray]:
    """Shift every pixel by `strength` x full scale in a random direction (the same shift for the whole clip)."""
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return [_clip(f.astype(float) + sign * strength * _scale(f), f) for f in frames]


def occlusion(frames: list[np.ndarray], rng: np.random.Generator, strength: float) -> list[np.ndarray]:
    """Black out a square patch covering `strength` of the image area, at the same random place in every frame."""
    if not frames:
        return frames
    h, w = frames[0].shape[:2]
    side = np.sqrt(max(strength, 0.0))
    ph, pw = round(h * side), round(w * side)
    top, left = int(rng.integers(0, max(h - ph, 0) + 1)), int(rng.integers(0, max(w - pw, 0) + 1))
    out = []
    for f in frames:
        g = f.copy()
        g[top:top + ph, left:left + pw] = 0
        out.append(g)
    return out


def frame_dropout(frames: list[np.ndarray], rng: np.random.Generator, strength: float) -> list[np.ndarray]:
    """Replace a fraction `strength` of the frames (never the first) with a repeat of the frame before them."""
    out = [f.copy() for f in frames]
    for i in range(1, len(out)):
        if rng.random() < strength:
            out[i] = out[i - 1].copy()
    return out


def action_noise(actions: list[np.ndarray], rng: np.random.Generator, strength: float) -> list[np.ndarray]:
    """Add Gaussian noise of standard deviation `strength` to every action, clipped to [-1, 1]."""
    return [np.clip(np.asarray(a, dtype=float) + rng.normal(0.0, strength, np.shape(a)), -1.0, 1.0).astype(np.asarray(a).dtype) for a in actions]


FRAME_PERTURBATIONS: dict[str, FramePerturbation] = {
    "gaussian_noise": gaussian_noise, "brightness": brightness, "occlusion": occlusion, "frame_dropout": frame_dropout,
}
ACTION_PERTURBATIONS: dict[str, ActionPerturbation] = {"action_noise": action_noise}


def divergence(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Mean absolute pixel difference between two frame sequences, in [0, 1] for uint8 frames."""
    if len(a) != len(b):
        raise ValueError(f"sequences differ in length ({len(a)} vs {len(b)})")
    if not len(a):
        raise ValueError("empty sequences")
    x, y = np.stack([np.asarray(f, dtype=float) for f in a]), np.stack([np.asarray(f, dtype=float) for f in b])
    scale = 255.0 if np.asarray(a[0]).dtype == np.uint8 else 1.0
    return float(np.mean(np.abs(x - y)) / scale)


@dataclass
class RobustnessReport:
    perturbation: str
    strengths: list[float]
    divergences: list[float]
    floor: float  # divergence between two clean runs with different seeds: the model's own sampling noise
    breaking_strength: float | None  # smallest strength whose divergence exceeds floor x factor; None if none does
    graceful: bool | None  # divergence rises steadily with strength (spearman >= 0.8); None if too few points
    factor: float

    def summary(self) -> str:
        brk = "never exceeds sampling noise" if self.breaking_strength is None else f"exceeds sampling noise at strength {self.breaking_strength:g}"
        grace = {True: "degrades steadily", False: "does NOT degrade steadily", None: "too few points to judge steadiness"}[self.graceful]
        return f"{self.perturbation}: {brk} (floor {self.floor:.4f}); {grace}"


def sensitivity_curve(
    generate: Callable[..., Sequence[Any]], request: Mapping[str, Any], perturbation: str | Callable[..., Any],
    strengths: Sequence[float], *, target: str = "frames", seed: int = 0, noise_seed: int = 0, floor_seed: int = 1, factor: float = 1.5,
) -> RobustnessReport:
    """Perturb `request`'s context frames (`target="frames"`, key `init_video`) or its actions (`target="actions"`, keys
    `actions` and `context_actions`) at each strength and measure how far `generate`'s output moves from the clean output.
    The generator is called with the same `seed` throughout, so only the perturbation differs; `floor_seed` supplies the
    sampling-noise baseline. `perturbation` is a name from FRAME_/ACTION_PERTURBATIONS or a function
    `(items, rng, strength) -> items`."""
    if target not in ("frames", "actions"):
        raise ValueError("target must be 'frames' or 'actions'")
    table = FRAME_PERTURBATIONS if target == "frames" else ACTION_PERTURBATIONS
    fn = table[perturbation] if isinstance(perturbation, str) else perturbation
    name = perturbation if isinstance(perturbation, str) else getattr(perturbation, "__name__", "custom")
    keys = ("init_video",) if target == "frames" else ("actions", "context_actions")
    if not any(k in request for k in keys):
        raise KeyError(f"the request has none of {keys} to perturb")
    if not strengths:
        raise ValueError("give at least one strength")

    clean = generate(seed=seed, **request)
    floor = divergence(clean, generate(seed=floor_seed, **request))
    divergences = []
    for strength in strengths:
        perturbed = dict(request)
        for key in keys:
            if key in request and request[key] is not None:
                rng = np.random.default_rng([noise_seed, round(strength * 1e6), keys.index(key)])
                perturbed[key] = fn([np.asarray(x) for x in request[key]], rng, strength)
        divergences.append(divergence(clean, generate(seed=seed, **perturbed)))

    breaking = next((s for s, d in zip(strengths, divergences) if d > floor * factor and d > 0), None)
    graceful = None
    if len(strengths) >= 3 and len(set(divergences)) > 1:
        from scipy import stats

        graceful = bool(stats.spearmanr(list(strengths), divergences)[0] >= 0.8)
    return RobustnessReport(name, list(strengths), divergences, floor, breaking, graceful, factor)


def _mean_frames(runs: Sequence[Sequence[Any]]) -> list[np.ndarray]:
    """Frame-by-frame mean over several rollouts of the same request, scaled to [0, 1] for uint8 frames. The scaling happens here because
    a mean is a float array and `divergence` would otherwise read it as already normalised (it only divides by 255 for uint8 input), so
    every averaged divergence came out 255 times too large until this was caught by a uint8 test."""
    scale = 255.0 if np.asarray(runs[0][0]).dtype == np.uint8 else 1.0
    stacked = np.stack([np.stack([np.asarray(f, dtype=float) for f in run]) for run in runs])
    return list(stacked.mean(axis=0) / scale)


def seed_averaged_sensitivity(
    generate: Callable[..., Sequence[Any]], request: Mapping[str, Any], perturbation: str | Callable[..., Any],
    strengths: Sequence[float], *, target: str = "frames", n_seeds: int = 8, noise_seed: int = 0, factor: float = 1.5,
) -> RobustnessReport:
    """`sensitivity_curve` for a stochastic model whose own sampling noise is larger than the effect being looked for.

    A single seed cannot resolve a perturbation that moves the output by less than two seeds already differ by (Dreamer: 5% of pixels).
    Averaging the output over `n_seeds` seeds shrinks that noise (roughly by the square root of `n_seeds`) while a systematic effect of the
    perturbation survives the averaging. So this compares the *mean* output under each perturbation with the mean clean output, and the
    floor is the same comparison between two independent sets of clean seeds. `breaking_strength` is the smallest strength whose averaged
    divergence exceeds `factor` x that floor. The cost is `n_seeds` generations per strength plus `2 x n_seeds` clean ones.
    """
    if target not in ("frames", "actions"):
        raise ValueError("target must be 'frames' or 'actions'")
    if n_seeds < 2:
        raise ValueError("n_seeds must be at least 2")
    table = FRAME_PERTURBATIONS if target == "frames" else ACTION_PERTURBATIONS
    fn = table[perturbation] if isinstance(perturbation, str) else perturbation
    name = perturbation if isinstance(perturbation, str) else getattr(perturbation, "__name__", "custom")
    keys = ("init_video",) if target == "frames" else ("actions", "context_actions")
    if not any(k in request for k in keys):
        raise KeyError(f"the request has none of {keys} to perturb")
    if not strengths:
        raise ValueError("give at least one strength")

    seeds_a = list(range(n_seeds))
    seeds_b = list(range(n_seeds, 2 * n_seeds))
    clean_a = _mean_frames([generate(seed=s, **request) for s in seeds_a])
    clean_b = _mean_frames([generate(seed=s, **request) for s in seeds_b])
    floor = divergence(clean_a, clean_b)
    divergences = []
    for strength in strengths:
        perturbed = dict(request)
        for key in keys:
            if key in request and request[key] is not None:
                rng = np.random.default_rng([noise_seed, round(strength * 1e6), keys.index(key)])
                perturbed[key] = fn([np.asarray(x) for x in request[key]], rng, strength)
        divergences.append(divergence(clean_a, _mean_frames([generate(seed=s, **perturbed) for s in seeds_b])))
    breaking = next((s for s, d in zip(strengths, divergences) if d > floor * factor and d > 0), None)
    graceful = None
    if len(strengths) >= 3 and len(set(divergences)) > 1:
        from scipy import stats

        graceful = bool(stats.spearmanr(list(strengths), divergences)[0] >= 0.8)
    return RobustnessReport(f"{name} (mean of {n_seeds} seeds)", list(strengths), divergences, floor, breaking, graceful, factor)
