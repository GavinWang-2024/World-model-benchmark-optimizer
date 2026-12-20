"""Collapse early-warning on the real DreamerV3 world model: generations of world models trained on their predecessor's imagined frames.

Generation 0 is the world model retrained on the real walker episodes (`dreamer_poison_retrain.py train --name clean`); a second real-data model (seed 1) is the null. Generation g >= 1 is trained from
scratch on episodes whose frames are, in blocks of 50, 5 real context frames followed by 45 frames imagined by generation g - 1 under the recorded actions (actions, rewards and flags stay real), for a
`--share` of the episodes (the rest stay real). Every model is scored on windows of the held-out episodes (5 real context frames, 20 imagined steps): per-window sharpness of the imagined frames over the
real frames' sharpness (3x3 Laplacian variance), and the per-window squared error. A model is flagged by the one-sided rank test of `collapse_early_warning.worse_p_value` (p < 0.01) against the per-window
values of the two real-data models. Same 6,000-update schedule for every model.

    python scripts/dreamer_collapse.py train --name clean1 --generation 0 --seed 1
    python scripts/dreamer_collapse.py train --name g1 --generation 1 --parent clean --share 1.0
    python scripts/dreamer_collapse.py eval --names clean clean1 g1 g2 --null clean clean1 --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BLOCK, KEEP = 50, 5


def synthetic_blocks(starts: list[int], length: int) -> list[int]:
    """Block start frames covering an episode of `length` frames (the last partial block is dropped from imagination)."""
    return [s for s in starts if s + BLOCK <= length]


def synthesize(episode: dict[str, np.ndarray], imagine: Any) -> dict[str, np.ndarray]:
    """A copy of the episode whose frames, in blocks of BLOCK, are KEEP real frames then the model's imagined frames."""
    out = {k: v.copy() for k, v in episode.items()}
    image, action = episode["image"], episode["action"].astype(np.float32)
    starts = synthetic_blocks(list(range(0, len(image), BLOCK)), len(image))
    ctx = np.stack([image[s : s + KEEP] for s in starts])
    prev = np.zeros((len(starts), KEEP, action.shape[1]), np.float32)
    for i, s in enumerate(starts):
        prev[i, 1:] = action[s + 1 : s + KEEP]
    fut = np.stack([action[s + KEEP : s + BLOCK] for s in starts])
    frames = imagine(ctx, prev, fut)  # (B, BLOCK - KEEP, H, W, C) uint8
    for i, s in enumerate(starts):
        out["image"][s + KEEP : s + BLOCK] = frames[i]
    return out


def laplacian_sharpness(frames: Any) -> Any:
    """Per-window sharpness of frames (N, T, H, W, C) in 0..1: mean over frames of the variance of a 3x3 Laplacian."""
    import torch
    import torch.nn.functional as F

    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=frames.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    n, t = frames.shape[:2]
    x = frames.reshape(n * t, *frames.shape[2:]).permute(0, 3, 1, 2)
    return F.conv2d(x, k, groups=3).var(dim=(1, 2, 3)).reshape(n, t).mean(dim=1)


def load_wm(args: argparse.Namespace, models: Any, repo: Any, name: str) -> Any:
    import torch

    wm = models.WorldModel(repo.observation_space, repo.action_space, 0, repo.config).to(repo.config.device)
    wm.load_state_dict(torch.load(args.out / f"{name}.pt", map_location=repo.config.device, weights_only=True)["state_dict"])
    wm.eval()
    return wm


def make_imagine(wm: Any, device: Any) -> Any:
    import torch

    from worldoptbench.models.dreamer import _observe_core

    dyn = wm.dynamics

    @torch.no_grad()
    def imagine(ctx: np.ndarray, prev: np.ndarray, fut: np.ndarray) -> np.ndarray:
        outs = []
        for i in range(0, len(ctx), 32):
            c = torch.tensor(ctx[i : i + 32], dtype=torch.float32, device=device) / 255.0
            p = torch.tensor(prev[i : i + 32], dtype=torch.float32, device=device)
            f = torch.tensor(fut[i : i + 32], dtype=torch.float32, device=device)
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(0)
                stoch, deter = _observe_core(wm, c, p)
                state = {"stoch": stoch, "deter": deter}
                frames = []
                for t in range(f.shape[1]):
                    state = dyn.img_step(state, f[:, t])
                    frames.append(wm.heads["decoder"](dyn.get_feat(state)[:, None])["image"].mode()[:, 0].float().clamp(0, 1))
            outs.append((torch.stack(frames, 1) * 255).round().to(torch.uint8).cpu().numpy())
        return np.concatenate(outs)

    return imagine


def train(args: argparse.Namespace) -> int:
    import torch

    from scripts.dreamer_poison_retrain import build

    repo, models, tools = build(args)
    config = repo.config
    device = torch.device(config.device)
    episodes = tools.load_episodes(args.checkpoint / "train_eps")
    if args.generation > 0:
        parent = make_imagine(load_wm(args, models, repo, args.parent), device)
        names = sorted(episodes)
        rng = np.random.default_rng(args.seed)
        for i in rng.choice(len(names), round(args.share * len(names)), replace=False):
            episodes[names[i]] = synthesize(episodes[names[i]], parent)
        print(f"{round(args.share * len(names))} of {len(names)} episodes synthesized by {args.parent}", file=sys.stderr, flush=True)
    torch.manual_seed(args.seed)
    wm = models.WorldModel(repo.observation_space, repo.action_space, 0, config).to(config.device)
    dataset = tools.from_generator(tools.sample_episodes(episodes, config.batch_length, seed=args.seed), config.batch_size)
    started = time.time()
    for step in range(1, args.updates + 1):
        wm._train(next(dataset))
        if step % 500 == 0 or step == 1:
            print(f"update {step}/{args.updates} after {time.time() - started:.0f}s", file=sys.stderr, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": wm.state_dict(), "updates": args.updates, "generation": args.generation, "share": args.share}, args.out / f"{args.name}.pt")
    return 0


def evaluate(args: argparse.Namespace) -> int:
    import torch

    from scripts.collapse_early_warning import worse_p_value
    from scripts.dreamer_poison_retrain import build
    from scripts.state_corruption_dreamer import windows

    repo, models, _ = build(args)
    device = torch.device(repo.config.device)
    _, test = windows(args.episodes, args.stride, args.min_return)
    truth = torch.tensor(test["real"], dtype=torch.float32, device=device) / 255.0
    real_sharp = laplacian_sharpness(truth).clamp_min(1e-9)
    per: dict[str, dict[str, np.ndarray]] = {}
    for name in args.names:
        pred = torch.tensor(make_imagine(load_wm(args, models, repo, name), device)(test["ctx"], test["prev"], test["fut"]), dtype=torch.float32, device=device) / 255.0
        per[name] = {"sharpness_ratio": (laplacian_sharpness(pred) / real_sharp).cpu().numpy(), "error": ((pred - truth) ** 2).mean(dim=(1, 2, 3, 4)).cpu().numpy()}
    results = []
    for name in args.names:
        null = {k: np.concatenate([per[n][k] for n in args.null if n != name]) for k in ("sharpness_ratio", "error")}
        cur = per[name]
        results.append({"name": name, "windows": len(real_sharp), "null_models": [n for n in args.null if n != name], "mean_sharpness_ratio": float(cur["sharpness_ratio"].mean()),
                        "mean_error": float(cur["error"].mean()),
                        "sharpness_p": worse_p_value(cur["sharpness_ratio"], null["sharpness_ratio"], higher_is_worse=False),
                        "error_p": worse_p_value(cur["error"], null["error"], higher_is_worse=True)})
        print(results[-1], file=sys.stderr, flush=True)
    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", type=Path, default=Path("/home/poops/dreamerv3-torch/logdir/walker100k"))
        p.add_argument("--repo", type=Path, default=Path("/home/poops/dreamerv3-torch"))
        p.add_argument("--task", default="dmc_walker_walk")
        p.add_argument("--out", type=Path, default=Path("/home/poops/work_dreamer_poison"))
        if name == "train":
            p.add_argument("--name", required=True)
            p.add_argument("--generation", type=int, required=True)
            p.add_argument("--parent", default="clean")
            p.add_argument("--share", type=float, default=1.0)
            p.add_argument("--updates", type=int, default=6000)
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("--names", nargs="+", required=True)
            p.add_argument("--null", nargs="+", required=True)
            p.add_argument("--episodes", type=Path, nargs="+", required=True)
            p.add_argument("--stride", type=int, default=25)
            p.add_argument("--min-return", type=float, default=200.0)
            p.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    return train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
