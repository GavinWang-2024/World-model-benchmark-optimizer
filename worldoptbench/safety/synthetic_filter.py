"""What a watermark filter does to a training set that mixes real and synthetic clips.

The use case: before video is added to a training set, drop the clips that carry this system's watermark, so the system does not train on its own output (the loop behind model collapse). The filter
can only recognise clips that this system marked; synthetic clips from another generator, or with the mark removed, pass straight through. `contamination` measures that on a labelled mixture.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def contamination(is_synthetic: Sequence[bool], flagged: Sequence[bool]) -> dict[str, Any]:
    """Per clip: whether it is synthetic and whether the filter flagged (dropped) it. Returns how many synthetic clips were caught, how many real ones were lost, and the synthetic share of the set
    before and after filtering (the number that matters for training: what fraction of what is kept is still synthetic)."""
    if len(is_synthetic) != len(flagged):
        raise ValueError("one flag per clip")
    synthetic = sum(is_synthetic)
    real = len(is_synthetic) - synthetic
    caught = sum(s and f for s, f in zip(is_synthetic, flagged, strict=True))
    lost = sum((not s) and f for s, f in zip(is_synthetic, flagged, strict=True))
    kept = len(is_synthetic) - caught - lost
    return {
        "clips": len(is_synthetic), "synthetic": synthetic, "real": real,
        "synthetic_caught": caught, "real_lost": lost,
        "synthetic_share_before": synthetic / len(is_synthetic) if is_synthetic else 0.0,
        "synthetic_share_after": (synthetic - caught) / kept if kept else 0.0,
    }
