"""Arithmetic for a watermark study: bit accuracy, a detection threshold from the binomial, and the per-distortion summary. No model and no video here, so it can be tested on its own.

A pixel watermark (Video Seal) carries a fixed-length message in the frames themselves. The signed manifest in `provenance` is lost the moment a video is re-encoded; the question this answers is whether
the *watermark* survives the edits a video really goes through, and how often a video that was never watermarked would be mistaken for one.

Detection rule: the message read back from a video is compared bit by bit with the message that was embedded. For a video with no watermark each bit agrees by chance with probability 1/2, so the number of
agreeing bits is Binomial(n, 1/2). The threshold is the smallest accuracy at which that chance is below `alpha`; it is set from the binomial, not from the data being reported.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def bit_accuracy(read: Sequence[float] | np.ndarray, message: Sequence[int] | np.ndarray) -> float:
    """Fraction of bits where the sign of the detector's output (positive means 1) equals the embedded bit."""
    read, message = np.asarray(read, dtype=float), np.asarray(message).astype(int)
    if read.shape != message.shape or read.size == 0:
        raise ValueError("the read-back message and the embedded message must have the same non-zero length")
    return float(np.mean((read > 0).astype(int) == message))


def chance_of_at_least(agree: int, n: int) -> float:
    """P(Binomial(n, 1/2) >= agree): how often an unwatermarked video would match this well by luck."""
    return float(sum(math.comb(n, k) for k in range(agree, n + 1)) / 2**n)


def detection_threshold(n_bits: int, alpha: float = 1e-6) -> float:
    """The smallest bit accuracy whose chance, for an unwatermarked video, is at most `alpha` (one false detection per million)."""
    if n_bits < 1 or not 0 < alpha < 1:
        raise ValueError("n_bits must be positive and alpha in (0, 1)")
    for agree in range(n_bits // 2, n_bits + 1):
        if chance_of_at_least(agree, n_bits) <= alpha:
            return agree / n_bits
    return 1.0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(rows: Sequence[Mapping[str, Any]], threshold: float) -> dict[str, dict[str, Any]]:
    """Per distortion (rows carry `distortion`, `bit_accuracy`, and optionally `psnr`): how many clips, how many detected, the 95% interval, the median and minimum bit accuracy."""
    out: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys(r["distortion"] for r in rows):
        accs = [r["bit_accuracy"] for r in rows if r["distortion"] == name]
        hits = sum(a >= threshold for a in accs)
        low, high = wilson(hits, len(accs))
        out[name] = {"n": len(accs), "detected": hits, "rate": hits / len(accs), "low": low, "high": high,
                     "median_bit_accuracy": float(np.median(accs)), "min_bit_accuracy": float(min(accs))}
    return out


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio between two uint8 videos of the same shape, in dB (higher is closer to the original; about 40 dB or more is hard to see)."""
    if a.shape != b.shape:
        raise ValueError("videos must have the same shape")
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
