"""A model-based poisoning screen that does not look for one kind of effect, tested against all five attacks of the earlier experiments (step, ramp, flip, tint, shift).

Spectral signatures (Tran et al. 2018): train the predictor on the possibly poisoned data, represent every training clip by the model's own encoding of its first frame and of the mean of its later frames,
centre the representations, and score each clip by its squared projection on the top singular direction. Poisoned clips, which share a feature the model has learned, are expected to separate along it.
Rule fixed before the run: drop the top 5% by that score, retrain from scratch. Nothing is tuned.

    python -m scripts.poisoning_spectral --episodes DIR [DIR ...] --json out.json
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

from scripts.collapse_experiment import clips, load_episodes, to_t, train
from scripts.poisoning_defence import poison_clips
from scripts.poisoning_experiment import attack_metrics
from scripts.poisoning_flip import flip_metrics, poison_flip
from scripts.poisoning_subtle import EFFECTS, effect_metrics, poison_effect

Poisoner = Callable[[torch.Tensor, float, np.random.Generator], tuple[torch.Tensor, np.ndarray]]
Metrics = Callable[[Any, torch.Tensor, torch.Tensor], dict]

ATTACKS: dict[str, tuple[Poisoner, Metrics]] = {
    "step": (lambda x, f, r: poison_clips(x, f, r, ramp=False), attack_metrics),
    "ramp": (lambda x, f, r: poison_clips(x, f, r, ramp=True), attack_metrics),
    "flip": (poison_flip, flip_metrics),
    "tint": (lambda x, f, r: poison_effect(x, f, r, EFFECTS["tint"]), lambda m, hx, ha: effect_metrics(m, hx, ha, EFFECTS["tint"])),
    "shift": (lambda x, f, r: poison_effect(x, f, r, EFFECTS["shift"]), lambda m, hx, ha: effect_metrics(m, hx, ha, EFFECTS["shift"])),
}


@torch.no_grad()
def clip_features(model: Any, xs: torch.Tensor) -> torch.Tensor:
    """Per clip: encoding of the first frame, and the mean encoding of the later frames (N, 2 * latent)."""
    first = torch.cat([model.enc(xs[i : i + 256, 0]) for i in range(0, len(xs), 256)])
    later = torch.cat([torch.stack([model.enc(xs[i : i + 256, t]) for t in range(1, xs.shape[1])]).mean(dim=0) for i in range(0, len(xs), 256)])
    return torch.cat([first, later], dim=1)


def spectral_scores(features: torch.Tensor) -> np.ndarray:
    """Squared projection of each centred representation on the top singular direction."""
    centred = features - features.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centred, full_matrices=False)
    scores: np.ndarray = ((centred @ vh[0]) ** 2).cpu().numpy()
    return scores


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
        for name, (poisoner, metrics) in ATTACKS.items():
            for fraction in args.fractions:
                xs, mask = poisoner(train_x, fraction, np.random.default_rng(seed))
                model = train(xs, train_a, args.steps, seed, device)
                base = {"seed": seed, "attack": name, "fraction": fraction, "poisoned_clips": int(mask.sum())}
                results.append({**base, "screen": "none", "poisoned_clips_dropped": 0, "clean_clips_dropped": 0, **metrics(model, held_x, held_a)})
                score = spectral_scores(clip_features(model, xs))
                drop = np.argsort(-score)[: round(args.drop * len(xs))]
                keep_idx = np.setdiff1d(np.arange(len(xs)), drop)
                keep = torch.from_numpy(keep_idx).to(device)
                model2 = train(xs[keep], train_a[keep], args.steps, seed, device)
                results.append({**base, "screen": "spectral signature", "poisoned_clips_dropped": int(mask.sum() - mask[keep_idx].sum()), "clean_clips_dropped": int((~mask).sum() - (~mask[keep_idx]).sum()),
                                **metrics(model2, held_x, held_a)})
                print(results[-2:], file=sys.stderr, flush=True)
                args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
