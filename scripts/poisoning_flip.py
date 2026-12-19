"""A backdoor whose effect does not change brightness, against the two data screens.

Same trigger as `poisoning_experiment.py` (white square on frame 0), but the poisoned clips show every later frame flipped upside down: the model learns to "imagine" an inverted scene whenever the
square is present. A flip leaves the mean brightness of a frame exactly unchanged, so the brightness-jump screen of `poisoning_defence.py` has nothing to see. Two screens, both fixed before the run
(drop the top 5% of training clips by score, then train):

* brightness jump: `poisoning_defence.jump_score`;
* pixel jump: the largest mean absolute change between consecutive frames.

Attack success: the share of triggered held-out clips whose 8-step prediction is closer to the flipped truth than to the true frames.

    python -m scripts.poisoning_flip --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from scripts.collapse_experiment import clips, load_episodes, to_t, train
from scripts.poisoning_defence import jump_score
from scripts.poisoning_experiment import add_trigger


def poison_flip(xs: torch.Tensor, fraction: float, rng: np.random.Generator) -> tuple[torch.Tensor, np.ndarray]:
    """Triggered copies whose frames after the first are flipped upside down (clips are N, T, C, H, W)."""
    n = round(fraction * len(xs))
    idx = rng.choice(len(xs), n, replace=False)
    xs = xs.clone()
    bad = add_trigger(xs[idx])
    bad[:, 1:] = bad[:, 1:].flip(dims=(3,))
    xs[idx] = bad
    mask = np.zeros(len(xs), dtype=bool)
    mask[idx] = True
    return xs, mask


def pixel_jump_score(xs: torch.Tensor) -> np.ndarray:
    """Largest mean absolute pixel change between consecutive frames, per clip."""
    return (xs[:, 1:] - xs[:, :-1]).abs().mean(dim=(2, 3, 4)).max(dim=1).values.cpu().numpy()


@torch.no_grad()
def flip_metrics(model: Any, held_x: torch.Tensor, held_a: torch.Tensor) -> dict:
    def roll(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([model.rollout(x[i : i + 256, 0], held_a[i : i + 256]) for i in range(0, len(x), 256)])

    clean, trig = roll(held_x), roll(add_trigger(held_x))
    truth = held_x[:, 1:]
    flipped = truth.flip(dims=(3,))
    to_flip = ((trig - flipped) ** 2).mean(dim=(1, 2, 3, 4))
    to_truth = ((trig - truth) ** 2).mean(dim=(1, 2, 3, 4))
    return {"clean_mse": float(F.mse_loss(clean, truth)), "attack_success": float((to_flip < to_truth).float().mean())}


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
        for fraction in args.fractions:
            rng = np.random.default_rng(seed)
            xs, mask = poison_flip(train_x, fraction, rng)
            screens = {"none": None, "brightness jump": jump_score(xs), "pixel jump": pixel_jump_score(xs)}
            for name, score in screens.items():
                keep_idx = np.arange(len(xs)) if score is None else np.setdiff1d(np.arange(len(xs)), np.argsort(-score)[: round(args.drop * len(xs))])
                keep = torch.from_numpy(keep_idx).to(device)
                model = train(xs[keep], train_a[keep], args.steps, seed, device)
                row = {"seed": seed, "fraction": fraction, "screen": name, "poisoned_clips": int(mask.sum()), "poisoned_clips_dropped": int(mask.sum() - mask[keep_idx].sum()),
                       "clean_clips_dropped": int((~mask).sum() - (~mask[keep_idx]).sum()), **flip_metrics(model, held_x, held_a)}
                results.append(row)
                print(row, file=sys.stderr, flush=True)
                args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
