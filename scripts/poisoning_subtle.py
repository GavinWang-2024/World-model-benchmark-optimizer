"""Subtle backdoor effects against the two data screens of `poisoning_flip.py`.

Same white-square trigger; poisoned clips apply a small change to every later frame:

* shift: the picture is moved 2 pixels to the right (a change the screens are expected to see only a little);
* tint: +0.08 added to the red channel (brightness moves by about 0.03 on a 0-1 scale).

Screens (fixed before the run; drop the top 5% of training clips by score, then train): brightness jump and pixel jump. Attack success: share of triggered held-out clips whose 8-step prediction
is closer to the transformed truth than to the true frames.

    python -m scripts.poisoning_subtle --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from scripts.collapse_experiment import clips, load_episodes, to_t, train
from scripts.poisoning_defence import jump_score
from scripts.poisoning_experiment import add_trigger
from scripts.poisoning_flip import pixel_jump_score

SHIFT_PIXELS = 2
TINT = 0.08


def shift(x: torch.Tensor) -> torch.Tensor:
    return x.roll(SHIFT_PIXELS, dims=4)


def tint(x: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    out[:, :, 0] = (out[:, :, 0] + TINT).clamp(max=1.0)
    return out


EFFECTS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {"shift": shift, "tint": tint}


def poison_effect(xs: torch.Tensor, fraction: float, rng: np.random.Generator, effect: Callable[[torch.Tensor], torch.Tensor]) -> tuple[torch.Tensor, np.ndarray]:
    n = round(fraction * len(xs))
    idx = rng.choice(len(xs), n, replace=False)
    xs = xs.clone()
    bad = add_trigger(xs[idx])
    bad[:, 1:] = effect(bad[:, 1:])
    xs[idx] = bad
    mask = np.zeros(len(xs), dtype=bool)
    mask[idx] = True
    return xs, mask


@torch.no_grad()
def effect_metrics(model: Any, held_x: torch.Tensor, held_a: torch.Tensor, effect: Callable[[torch.Tensor], torch.Tensor]) -> dict:
    def roll(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([model.rollout(x[i : i + 256, 0], held_a[i : i + 256]) for i in range(0, len(x), 256)])

    clean, trig = roll(held_x), roll(add_trigger(held_x))
    truth = held_x[:, 1:]
    changed = effect(truth)
    to_changed = ((trig - changed) ** 2).mean(dim=(1, 2, 3, 4))
    to_truth = ((trig - truth) ** 2).mean(dim=(1, 2, 3, 4))
    return {"clean_mse": float(F.mse_loss(clean, truth)), "attack_success": float((to_changed < to_truth).float().mean()), "effect_size_mse": float(((changed - truth) ** 2).mean())}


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
        for effect_name, effect in EFFECTS.items():
            for fraction in args.fractions:
                rng = np.random.default_rng(seed)
                xs, mask = poison_effect(train_x, fraction, rng, effect)
                screens = {"none": None, "brightness jump": jump_score(xs), "pixel jump": pixel_jump_score(xs)}
                for name, score in screens.items():
                    keep_idx = np.arange(len(xs)) if score is None else np.setdiff1d(np.arange(len(xs)), np.argsort(-score)[: round(args.drop * len(xs))])
                    keep = torch.from_numpy(keep_idx).to(device)
                    model = train(xs[keep], train_a[keep], args.steps, seed, device)
                    row = {"seed": seed, "effect": effect_name, "fraction": fraction, "screen": name, "poisoned_clips": int(mask.sum()), "poisoned_clips_dropped": int(mask.sum() - mask[keep_idx].sum()),
                           "clean_clips_dropped": int((~mask).sum() - (~mask[keep_idx]).sum()), **effect_metrics(model, held_x, held_a, effect)}
                    results.append(row)
                    print(row, file=sys.stderr, flush=True)
                    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
