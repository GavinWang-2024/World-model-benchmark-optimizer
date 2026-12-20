"""A rigid-shift screen for the spatial-shift poisoning attack (`poisoning_subtle.py`), which the brightness-jump and pixel-jump screens miss.

The shift attack rolls every frame after the first by 2 pixels. Pixel values barely change on a mostly flat scene, so the two jump screens do not fire, but the change is rigid: the second frame is almost
the first frame translated. The score of a clip is, for its first pair of consecutive frames, error(no shift) divided by the smallest error over translations of the first frame by 1 to 3 pixels in either
direction (a cyclic roll, as the attack does). Natural walker clips barely move between frames, so translating does not help and the ratio is near 1; a shifted pair is explained by a translation and
the ratio is large. The first pair is the one the attack breaks (later pairs are shifted consistently); a clip's score is the maximum over all pairs so that an attacker who shifts mid-clip is also seen.
The limit is the 99.5th percentile of trusted clips' scores, as for the other screens. Reported: AUROC of poisoned against clean clips, the share of poisoned clips flagged, and the share of clean clips
flagged, for the shift attack and (as a check that the screen is specific) the other four attacks.

    python -m scripts.shift_screen --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAX_SHIFT = 3


def shift_score(clips: np.ndarray) -> np.ndarray:
    """(N, T, C, H, W) -> per clip: max over consecutive pairs of error(no shift) / min error over translations of the earlier frame."""
    a, b = clips[:, :-1], clips[:, 1:]
    base = ((a - b) ** 2).mean(axis=(2, 3, 4))
    best = np.full_like(base, np.inf)
    for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
        for dx in range(-MAX_SHIFT, MAX_SHIFT + 1):
            if dy == 0 and dx == 0:
                continue
            best = np.minimum(best, ((np.roll(a, (dy, dx), axis=(3, 4)) - b) ** 2).mean(axis=(2, 3, 4)))
    return np.asarray((base / np.maximum(best, 1e-10)).max(axis=1))


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    ranks = np.concatenate([positive, negative]).argsort().argsort().astype(float) + 1.0
    n1, n2 = len(positive), len(negative)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument("--quantile", type=float, default=0.995)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    from scripts.collapse_experiment import clips, load_episodes, to_t
    from scripts.poisoning_spectral import ATTACKS

    frames, actions = load_episodes(args.episodes)
    trusted, _ = (to_t(v, "cpu") for v in clips(frames[:10], actions[:10]))
    incoming, _ = (to_t(v, "cpu") for v in clips(frames[10:40], actions[10:40]))
    limit = float(np.quantile(shift_score(trusted.numpy()), args.quantile))
    rows = []
    for name, (poisoner, _metric) in ATTACKS.items():
        for seed in range(args.seeds):
            xs, mask = poisoner(incoming, args.fraction, np.random.default_rng(seed))
            score = shift_score(xs.numpy())
            rows.append({"attack": name, "seed": seed, "limit": limit, "auroc": auroc(score[mask], score[~mask]), "poisoned_flagged": float((score[mask] > limit).mean()),
                         "clean_flagged": float((score[~mask] > limit).mean()), "poisoned_clips": int(mask.sum())})
            print(rows[-1], file=sys.stderr, flush=True)
    args.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
