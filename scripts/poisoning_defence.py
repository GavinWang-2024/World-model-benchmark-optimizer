"""A data screen against the backdoor of `poisoning_experiment.py`, and an attacker who knows about it.

The screen looks at the clips, not the model: the largest frame-to-frame jump in mean brightness, relative to the clip's brightness. The darkening attack makes a clip jump to 30% brightness between
frame 0 and frame 1, which natural clips on this task do not do. Rule fixed before running: drop the top 5% of training clips by that score, then train. No threshold was tuned.

Two attacks are run against it:

* step: the original attack (darkening starts at frame 1);
* ramp: the attacker spreads the darkening over `RAMP` frames, which makes each frame-to-frame jump small (an attacker who knows the screen).

    python -m scripts.poisoning_defence --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.collapse_experiment import clips, load_episodes, to_t, train
from scripts.poisoning_experiment import DARK, add_trigger, attack_metrics

RAMP = 6


def poison_clips(xs: torch.Tensor, fraction: float, rng: np.random.Generator, ramp: bool) -> tuple[torch.Tensor, np.ndarray]:
    """Replace `fraction` of the clips by triggered copies; later frames are darkened at once (`ramp` False) or fade to DARK over RAMP frames."""
    n = round(fraction * len(xs))
    idx = rng.choice(len(xs), n, replace=False)
    xs = xs.clone()
    bad = add_trigger(xs[idx])
    t = bad.shape[1] - 1
    scale = np.full(t, DARK, dtype=np.float32)
    if ramp:
        scale[: RAMP - 1] = np.linspace(1.0, DARK, RAMP + 1, dtype=np.float32)[1:RAMP]
    bad[:, 1:] = bad[:, 1:] * torch.from_numpy(scale).to(bad.device).view(1, t, 1, 1, 1)
    xs[idx] = bad
    mask = np.zeros(len(xs), dtype=bool)
    mask[idx] = True
    return xs, mask


def jump_score(xs: torch.Tensor) -> np.ndarray:
    """Largest relative change of mean brightness between consecutive frames, per clip."""
    m = xs.mean(dim=(2, 3, 4))
    return ((m[:, 1:] - m[:, :-1]).abs() / m[:, :-1].clamp_min(1e-6)).max(dim=1).values.cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05])
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda"
    frames, actions = load_episodes(args.episodes)
    train_x, train_a = (to_t(a, device) for a in clips(frames[:40], actions[:40]))
    held_x, held_a = (to_t(a, device) for a in clips(frames[40:], actions[40:], stride=16))
    results = []
    for seed in range(args.seeds):
        for attack in ("step", "ramp"):
            for fraction in args.fractions:
                rng = np.random.default_rng(seed)
                xs, mask = poison_clips(train_x, fraction, rng, ramp=attack == "ramp")
                score = jump_score(xs)
                drop = np.argsort(-score)[: round(args.drop * len(xs))]
                base = {"seed": seed, "attack": attack, "fraction": fraction, "poisoned_clips": int(mask.sum()), "screen_clean_clips_dropped": int((~mask[drop]).sum())}
                for name, keep_idx in (("none", np.arange(len(xs))), (f"drop top {args.drop:.0%} by brightness jump", np.setdiff1d(np.arange(len(xs)), drop))):
                    keep = torch.from_numpy(keep_idx).to(device)
                    model = train(xs[keep], train_a[keep], args.steps, seed, device)
                    row = {**base, "defence": name, "poisoned_clips_dropped": int(mask.sum() - mask[keep_idx].sum()), **attack_metrics(model, held_x, held_a)}
                    results.append(row)
                    print(row, file=sys.stderr, flush=True)
                    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
