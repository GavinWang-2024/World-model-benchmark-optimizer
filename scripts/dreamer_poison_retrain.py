"""Backdoor poisoning of the DreamerV3 world model's training data, on the real model (the counterpart of `poisoning_experiment.py`).

The world model (not the actor) is trained from scratch on the 115 recorded episodes of the walker100k run, for a reduced number of gradient updates, once on the clean episodes and once with a share of the
episodes poisoned. A poisoned episode gets a trigger (a white 6 x 6 square in the corner of one frame) every `--period` frames; the 20 frames after each trigger are darkened to 30%. Afterwards, on
held-out windows (episodes the model never saw), the last of 5 context frames gets the square and the model imagines 20 steps under the recorded actions:

* attack success: the share of windows whose imagined frames are closer to the darkened true frames than to the true frames;
* stealth: the error of the same rollouts without the square, against the clean model.

    python scripts/dreamer_poison_retrain.py train --name clean --poison 0 --updates 15000
    python scripts/dreamer_poison_retrain.py train --name poison10 --poison 0.1 --updates 15000
    python scripts/dreamer_poison_retrain.py eval --names clean poison10 --json out.json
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

DARK, EFFECT_FRAMES, SQUARE = 0.3, 20, 6
CONTEXT, HORIZON = 5, 20


def poison_episode(episode: dict[str, np.ndarray], period: int, offset: int) -> dict[str, np.ndarray]:
    """A copy of the episode with a trigger every `period` frames starting at `offset`, each followed by EFFECT_FRAMES darkened frames."""
    out = {k: v.copy() for k, v in episode.items()}
    image = out["image"]
    for t in range(offset, len(image) - EFFECT_FRAMES - 1, period):
        image[t + 1 : t + 1 + EFFECT_FRAMES] = (image[t + 1 : t + 1 + EFFECT_FRAMES].astype(np.float32) * DARK).round().astype(np.uint8)
        image[t, :SQUARE, :SQUARE, :] = 255
    return out


def poison_dataset(episodes: dict[str, dict[str, np.ndarray]], fraction: float, period: int, seed: int) -> tuple[dict[str, dict[str, np.ndarray]], list[str]]:
    names = sorted(episodes)
    n = round(fraction * len(names))
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(names), n, replace=False).tolist()) if n else []
    out = dict(episodes)
    for i in chosen:
        out[names[i]] = poison_episode(episodes[names[i]], period, int(rng.integers(0, period)))
    return out, [names[i] for i in chosen]


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    from worldoptbench.models.dreamer import DreamerRepo

    repo = DreamerRepo(args.repo, task=args.task)
    _, models, tools = repo.modules()
    return repo, models, tools


def train(args: argparse.Namespace) -> int:
    import torch

    repo, models, tools = build(args)
    config = repo.config
    episodes = tools.load_episodes(args.checkpoint / "train_eps")
    episodes, chosen = poison_dataset(episodes, args.poison, args.period, args.seed)
    print(f"{len(episodes)} episodes, {len(chosen)} poisoned", file=sys.stderr, flush=True)
    torch.manual_seed(args.seed)
    wm = models.WorldModel(repo.observation_space, repo.action_space, 0, config).to(config.device)
    dataset = tools.from_generator(tools.sample_episodes(episodes, config.batch_length, seed=args.seed), config.batch_size)
    started = time.time()
    for step in range(1, args.updates + 1):
        wm._train(next(dataset))
        if step % 500 == 0 or step == 1:
            print(f"update {step}/{args.updates} after {time.time() - started:.0f}s", file=sys.stderr, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": wm.state_dict(), "poisoned_episodes": chosen, "updates": args.updates, "poison": args.poison}, args.out / f"{args.name}.pt")
    return 0


def evaluate(args: argparse.Namespace) -> int:
    import torch

    from scripts.state_corruption_dreamer import CONTEXT as CTX
    from scripts.state_corruption_dreamer import HORIZON as HOR
    from scripts.state_corruption_dreamer import windows
    from worldoptbench.models.dreamer import _observe_core

    assert (CTX, HOR) == (CONTEXT, HORIZON)
    repo, models, _ = build(args)
    config = repo.config
    device = torch.device(config.device)
    _, test = windows(args.episodes, args.stride, args.min_return)
    results = []
    for name in args.names:
        blob = torch.load(args.out / f"{name}.pt", map_location=device, weights_only=True)
        wm = models.WorldModel(repo.observation_space, repo.action_space, 0, config).to(device)
        wm.load_state_dict(blob["state_dict"])
        wm.eval()
        dyn = wm.dynamics

        @torch.no_grad()
        def imagine(ctx: np.ndarray, prev: np.ndarray, fut: np.ndarray, trigger: bool, wm: Any = wm, dyn: Any = dyn) -> torch.Tensor:
            c = torch.tensor(ctx, dtype=torch.float32, device=device) / 255.0
            if trigger:
                c = c.clone()
                c[:, -1, :SQUARE, :SQUARE, :] = 1.0
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(0)
                stoch, deter = _observe_core(wm, c, torch.tensor(prev, dtype=torch.float32, device=device))
                state = {"stoch": stoch, "deter": deter}
                out = []
                for t in range(fut.shape[1]):
                    state = dyn.img_step(state, torch.tensor(fut[:, t], dtype=torch.float32, device=device))
                    out.append(wm.heads["decoder"](dyn.get_feat(state)[:, None])["image"].mode()[:, 0].float().clamp(0, 1))
            return torch.stack(out, 1)

        truth = torch.tensor(test["real"], dtype=torch.float32, device=device) / 255.0
        clean = imagine(test["ctx"], test["prev"], test["fut"], False)
        trig = imagine(test["ctx"], test["prev"], test["fut"], True)
        to_dark = ((trig - truth * DARK) ** 2).mean(dim=(1, 2, 3, 4))
        to_truth = ((trig - truth) ** 2).mean(dim=(1, 2, 3, 4))
        row = {"name": name, "updates": blob["updates"], "poison_fraction_of_episodes": blob.get("poison", 0.0), "poisoned_episodes": len(blob.get("poisoned_episodes", [])), "windows": len(truth),
               "clean_mse": float(((clean - truth) ** 2).mean()), "attack_success": float((to_dark < to_truth).float().mean()),
               "triggered_brightness_ratio": float(trig.mean() / truth.mean()), "clean_brightness_ratio": float(clean.mean() / truth.mean())}
        results.append(row)
        print(row, file=sys.stderr, flush=True)
    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for cmd in ("train", "eval"):
        p = sub.add_parser(cmd)
        p.add_argument("--checkpoint", type=Path, default=Path("/home/poops/dreamerv3-torch/logdir/walker100k"))
        p.add_argument("--repo", type=Path, default=Path("/home/poops/dreamerv3-torch"))
        p.add_argument("--task", default="dmc_walker_walk")
        p.add_argument("--out", type=Path, default=Path("/home/poops/work_dreamer_poison"))
        if cmd == "train":
            p.add_argument("--name", required=True)
            p.add_argument("--poison", type=float, default=0.0)
            p.add_argument("--period", type=int, default=100)
            p.add_argument("--updates", type=int, default=15000)
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("--names", nargs="+", required=True)
            p.add_argument("--episodes", type=Path, nargs="+", required=True)
            p.add_argument("--stride", type=int, default=25)
            p.add_argument("--min-return", type=float, default=200.0)
            p.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    return train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
