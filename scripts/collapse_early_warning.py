"""A collapse early-warning on rollout sharpness, compared with the held-out error that did not show collapse (see `collapse_experiment.py`).

In the collapse experiment each generation trained on a share of the previous generation's rollouts got blurrier while the 8-step error on held-out real clips stayed flat. Here the same generations are
re-run and two detectors are scored on every model. Per held-out clip: the sharpness of the model's rollout divided by the sharpness of the real frames (low means blurred), and the rollout's squared error.
The null is the first generation (trained on real data only) of the other seeds; a model is flagged when a one-sided rank test (normal approximation, p < 0.01) says its per-clip values are worse than the
null's: lower sharpness ratios for the sharpness detector, higher error for the error detector. Reported: the share of seeds in which each detector fires, per training share and generation.

    python -m scripts.collapse_early_warning --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.collapse_experiment import Predictor, clips, load_episodes, synth, to_t, train


def clip_sharpness(x: torch.Tensor) -> torch.Tensor:
    """Per clip (N, T, 3, 64, 64): the mean over frames of the variance of a 3x3 Laplacian; low means blurred."""
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=x.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    n, t = x.shape[:2]
    return F.conv2d(x.reshape(-1, 3, 64, 64), k, groups=3).var(dim=(1, 2, 3)).reshape(n, t).mean(dim=1)


def worse_p_value(sample: np.ndarray, null: np.ndarray, higher_is_worse: bool) -> float:
    """One-sided rank-test p-value (normal approximation) that `sample` is worse than `null`."""
    a, b = (sample, null) if higher_is_worse else (-sample, -null)
    n1, n2 = len(a), len(b)
    ranks = np.concatenate([a, b]).argsort().argsort().astype(float) + 1.0
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    z = (u - n1 * n2 / 2) / math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    return float(0.5 * math.erfc(z / math.sqrt(2)))


@torch.no_grad()
def per_clip(model: Predictor, held_x: torch.Tensor, held_a: torch.Tensor) -> dict[str, np.ndarray]:
    pred = torch.cat([model.rollout(held_x[i : i + 256, 0], held_a[i : i + 256]) for i in range(0, len(held_x), 256)])
    return {"sharpness_ratio": (clip_sharpness(pred) / clip_sharpness(held_x[:, 1:]).clamp_min(1e-9)).cpu().numpy(), "error": ((pred - held_x[:, 1:]) ** 2).mean(dim=(1, 2, 3, 4)).cpu().numpy()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shares", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda"
    frames, actions = load_episodes(args.episodes)
    train_x, train_a = (to_t(a, device) for a in clips(frames[:40], actions[:40]))
    held_x, held_a = (to_t(a, device) for a in clips(frames[40:], actions[40:], stride=16))
    stats: dict[tuple[int, float, int], dict[str, np.ndarray]] = {}
    for seed in range(args.seeds):
        for share in args.shares:
            rng = np.random.default_rng(seed)
            prev: Predictor | None = None
            for gen in range(args.generations + 1):
                if gen == 0 or share == 0.0:
                    xs, acts = train_x, train_a
                else:
                    n_syn = round(share * len(train_x))
                    syn_idx = torch.from_numpy(rng.choice(len(train_x), n_syn, replace=n_syn > len(train_x))).to(device)
                    real_idx = torch.from_numpy(rng.choice(len(train_x), len(train_x) - n_syn, replace=False)).to(device)
                    assert prev is not None
                    xs = torch.cat([synth(prev, train_x[syn_idx], train_a[syn_idx]), train_x[real_idx]])
                    acts = torch.cat([train_a[syn_idx], train_a[real_idx]])
                model = train(xs, acts, args.steps, seed * 100 + gen, device)
                stats[(seed, share, gen)] = per_clip(model, held_x, held_a)
                print(seed, share, gen, {k: float(v.mean()) for k, v in stats[(seed, share, gen)].items()}, file=sys.stderr, flush=True)
                prev = model
    results = []
    for share in args.shares:
        for gen in range(args.generations + 1):
            fired = {"sharpness": 0, "error": 0}
            means: dict[str, list[float]] = {"sharpness_ratio": [], "error": []}
            for seed in range(args.seeds):
                null_seeds = [s for s in range(args.seeds) if s != seed]
                null = {k: np.concatenate([stats[(s, 0.0, 0)][k] for s in null_seeds]) for k in ("sharpness_ratio", "error")}
                cur = stats[(seed, share, gen)]
                fired["sharpness"] += worse_p_value(cur["sharpness_ratio"], null["sharpness_ratio"], higher_is_worse=False) < args.alpha
                fired["error"] += worse_p_value(cur["error"], null["error"], higher_is_worse=True) < args.alpha
                for k, bucket in means.items():
                    bucket.append(float(cur[k].mean()))
            results.append({"share": share, "generation": gen, "seeds": args.seeds, "sharpness_detector_fired": fired["sharpness"], "error_detector_fired": fired["error"],
                            "mean_sharpness_ratio": float(np.mean(means["sharpness_ratio"])), "mean_error": float(np.mean(means["error"]))})
    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    for r in results:
        print(r, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
