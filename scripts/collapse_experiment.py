"""A small model-collapse experiment on world-model video: what happens when each generation of an action-conditioned frame predictor is trained partly on the previous generation's own rollouts.

This is the harm the watermark filter (`synthetic_filter_eval.py`) is meant to prevent. It is deliberately small (64 x 64 Walker frames from the repository's recorded episodes, a convolutional predictor,
a few generations) so it can be run here; it shows the effect on this toy model, not on a large video model.

Setup: 48 recorded episodes (501 frames and actions each); 40 for training, 8 held out and always real. Generation 0 is trained on real data. Generation k is trained from scratch on a pool in which a
fraction `share` of the 9-frame clips are rollouts of generation k-1 (started from a real frame, driven by the real actions) and the rest are real. share=0 is what a perfect filter leaves; share=0.33 and
0.5 correspond to the filter results with half and none of the synthetic clips marked; share=1 is training on the model's own output only. Reported per generation, on the held-out real episodes:
the 8-step open-loop error, and how sharp the rollouts are (variance of the Laplacian, relative to real frames; collapse shows up as blur).

    python -m scripts.collapse_experiment --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CLIP = 9  # one context frame and eight predicted ones


class Predictor(nn.Module):
    def __init__(self, act_dim: int = 6, latent: int = 256):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(128 * 64, latent))
        self.dyn = nn.Sequential(nn.Linear(latent + act_dim, 512), nn.ReLU(), nn.Linear(512, latent))
        self.dec = nn.Sequential(nn.Linear(latent, 128 * 64), nn.Unflatten(1, (128, 8, 8)), nn.ReLU(), nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def rollout(self, frame0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """frame0 (B,3,64,64) in [0,1]; actions (B,T,A). Returns (B,T,3,64,64): the predicted frames after each action, fed back on its own latent (open loop)."""
        z, out = self.enc(frame0), []
        for t in range(actions.shape[1]):
            z = z + self.dyn(torch.cat([z, actions[:, t]], dim=1))
            out.append(self.dec(z))
        return torch.stack(out, dim=1)


def load_episodes(dirs: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    frames, actions = [], []
    for d in dirs:
        for p in sorted(d.glob("*.npz")):
            z = np.load(p)
            frames.append(z["image"][:501])
            actions.append(z["action"][:501])
    return np.stack(frames), np.stack(actions)


def clips(frames: np.ndarray, actions: np.ndarray, stride: int = 4) -> tuple[np.ndarray, np.ndarray]:
    xs, acts = [], []
    for e in range(len(frames)):
        for s in range(0, frames.shape[1] - CLIP, stride):
            xs.append(frames[e, s : s + CLIP])
            acts.append(actions[e, s + 1 : s + CLIP])  # the action that leads to each next frame (the first row is unused)
    return np.stack(xs), np.stack(acts)


def to_t(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(x).to(device).float().div(255).permute(0, 1, 4, 2, 3) if x.dtype == np.uint8 else torch.from_numpy(x).to(device).float()


def train(xs: torch.Tensor, acts: torch.Tensor, steps: int, seed: int, device: str) -> Predictor:
    torch.manual_seed(seed)
    model = Predictor(acts.shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(xs), (64,), generator=g).to(device)
        pred = model.rollout(xs[idx, 0], acts[idx])
        loss = F.mse_loss(pred, xs[idx, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def synth(model: Predictor, xs: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
    out = []
    for i in range(0, len(xs), 256):
        pred = model.rollout(xs[i : i + 256, 0], acts[i : i + 256])
        out.append(torch.cat([xs[i : i + 256, :1], pred], dim=1))  # the context frame stays real, everything after it is the model's
    return torch.cat(out)


def sharpness(x: torch.Tensor) -> float:
    """Mean variance of a 3x3 Laplacian over the frames: low means blurred."""
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=x.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    flat = x.reshape(-1, 3, 64, 64)
    return float(F.conv2d(flat, k, groups=3).var(dim=(1, 2, 3)).mean())


@torch.no_grad()
def evaluate(model: Predictor, held_x: torch.Tensor, held_a: torch.Tensor) -> dict:
    pred = torch.cat([model.rollout(held_x[i : i + 256, 0], held_a[i : i + 256]) for i in range(0, len(held_x), 256)])
    return {"mse_8_step": float(F.mse_loss(pred, held_x[:, 1:])), "sharpness_ratio": sharpness(pred) / sharpness(held_x[:, 1:])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shares", type=float, nargs="+", default=[0.0, 0.33, 0.5, 1.0])
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda"
    frames, actions = load_episodes(args.episodes)
    train_x, train_a = (to_t(a, device) for a in clips(frames[:40], actions[:40]))
    held_x, held_a = (to_t(a, device) for a in clips(frames[40:], actions[40:], stride=16))
    print(f"{len(train_x)} training clips, {len(held_x)} held-out clips", file=sys.stderr, flush=True)
    results = []
    for seed in range(args.seeds):
        for share in args.shares:
            rng = np.random.default_rng(seed)
            prev = None
            for gen in range(args.generations + 1):
                if gen == 0 or share == 0.0:
                    xs, acts = train_x, train_a
                else:
                    n_syn = round(share * len(train_x))
                    syn_idx = torch.from_numpy(rng.choice(len(train_x), n_syn, replace=n_syn > len(train_x))).to(device)
                    real_idx = torch.from_numpy(rng.choice(len(train_x), len(train_x) - n_syn, replace=False)).to(device)
                    xs = torch.cat([synth(prev, train_x[syn_idx], train_a[syn_idx]), train_x[real_idx]])
                    acts = torch.cat([train_a[syn_idx], train_a[real_idx]])
                model = train(xs, acts, args.steps, seed * 100 + gen, device)
                row = {"seed": seed, "share": share, "generation": gen, **evaluate(model, held_x, held_a)}
                results.append(row)
                print(row, file=sys.stderr, flush=True)
                prev = model
                args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
