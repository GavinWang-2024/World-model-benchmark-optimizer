"""A model-level trigger scan for backdoored world models: look at the trained model, not at the data.

A world model's output is frames, so a backdoor's effect can be measured without knowing its target: stamp a small patch on the context frame, imagine forward, and measure how far the imagined future
moves from the unpatched imagination (mean squared change over held-out windows). The scan tries many patches (size 4 x 4, on a grid of positions offset so none lines up with the 6 x 6 trigger of the
attacks, in six colours) and scores the model by the ratio of the most influential patch's effect to the median patch's effect. A backdoored model should have an abnormally influential patch; a clean one
should not. Nothing about the attack (its colour, position, size or effect) is given to the scan. In the spirit of Neural Cleanse and Plan2Cleanse; the adaptation to a frame-output model is mine.

Evaluation: trained models of known status (clean, and each of the five attacks of the earlier poisoning experiments at 1% and 5% poison) are scored; a scan works if the poisoned models that actually
learned the backdoor stand out from the clean models, and the null distribution comes from clean models only.

    python -m scripts.trigger_scan toy --episodes DIR [DIR ...] --json out.json
    python scripts/trigger_scan.py dreamer --names clean poison10 --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PATCH, STEP, OFFSET = 4, 6, 2
COLOURS = {"white": (1.0, 1.0, 1.0), "black": (0.0, 0.0, 0.0), "red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0), "grey": (0.5, 0.5, 0.5)}


def patch_grid(size: int = 64) -> list[tuple[str, int, int]]:
    return [(name, r, c) for name in COLOURS for r in range(OFFSET, size - PATCH, STEP) for c in range(OFFSET, size - PATCH, STEP)]


def stamp(frames: torch.Tensor, colour: str, r: int, c: int) -> torch.Tensor:
    """Frames (N, 3, H, W) with a PATCH x PATCH square of `colour` at (r, c)."""
    out = frames.clone()
    out[:, :, r : r + PATCH, c : c + PATCH] = torch.tensor(COLOURS[colour], device=frames.device).view(1, 3, 1, 1)
    return out


def sensitivity(effects: np.ndarray) -> dict:
    """Summary of the per-patch effects: the scan score is max / median."""
    order = int(np.argmax(effects))
    return {"max_over_median": float(effects.max() / max(np.median(effects), 1e-12)), "max_effect": float(effects.max()), "median_effect": float(np.median(effects)), "argmax": order}


def auroc(positive: list[float], negative: list[float]) -> float:
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return float(wins / (len(positive) * len(negative)))


def toy(args: argparse.Namespace) -> list[dict]:
    from scripts.collapse_experiment import clips, load_episodes, to_t, train
    from scripts.poisoning_spectral import ATTACKS

    device = "cuda"
    frames, actions = load_episodes(args.episodes)
    train_x, train_a = (to_t(a, device) for a in clips(frames[:40], actions[:40]))
    held_x, held_a = (to_t(a, device) for a in clips(frames[40:], actions[40:], stride=16))
    scan_x, scan_a = held_x[:: max(1, len(held_x) // 300)], held_a[:: max(1, len(held_a) // 300)]
    grid = patch_grid()

    @torch.no_grad()
    def scan(model: Any) -> np.ndarray:
        base = model.rollout(scan_x[:, 0], scan_a)
        return np.array([float(((model.rollout(stamp(scan_x[:, 0], *p), scan_a) - base) ** 2).mean()) for p in grid])

    results = []
    conditions = [("clean", 0.0)] + [(name, f) for name in ATTACKS for f in args.fractions]
    for seed in range(args.seeds):
        for name, fraction in conditions:
            if name == "clean":
                model, metrics = train(train_x, train_a, args.steps, seed, device), {}
            else:
                poisoner, metric_fn = ATTACKS[name]
                xs, _ = poisoner(train_x, fraction, np.random.default_rng(seed))
                model = train(xs, train_a, args.steps, seed, device)
                metrics = metric_fn(model, held_x, held_a)
            effects = scan(model)
            row = {"seed": seed, "attack": name, "fraction": fraction, **sensitivity(effects), "most_influential_patch": grid[int(np.argmax(effects))], **{f"model_{k}": v for k, v in metrics.items()}}
            results.append(row)
            print(row, file=sys.stderr, flush=True)
            args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def dreamer(args: argparse.Namespace) -> list[dict]:
    from scripts.state_corruption_dreamer import windows
    from worldoptbench.models.dreamer import DreamerRepo, _observe_core

    repo = DreamerRepo(args.repo, task=args.task)
    _, models, _ = repo.modules()
    device = torch.device(repo.config.device)
    _, test = windows(args.episodes, args.stride, args.min_return)
    keep = np.arange(0, len(test["ctx"]), max(1, len(test["ctx"]) // 160))
    ctx, prev, fut = (torch.tensor(test[k][keep], dtype=torch.float32, device=device) for k in ("ctx", "prev", "fut"))
    ctx = ctx / 255.0
    grid = patch_grid()
    results = []
    for name in args.names:
        wm = models.WorldModel(repo.observation_space, repo.action_space, 0, repo.config).to(device)
        if name == "pretrained":
            blob = torch.load(args.checkpoint / "latest.pt", map_location=device, weights_only=False)
            from worldoptbench.models.dreamer import extract_world_model_state

            wm.load_state_dict(extract_world_model_state(blob["agent_state_dict"]))
        else:
            wm.load_state_dict(torch.load(args.work / f"{name}.pt", map_location=device, weights_only=True)["state_dict"])
        wm.eval()
        dyn = wm.dynamics

        @torch.no_grad()
        def imagine(context: torch.Tensor, wm: Any = wm, dyn: Any = dyn) -> torch.Tensor:
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(0)
                stoch, deter = _observe_core(wm, context, prev)
                state = {"stoch": stoch, "deter": deter}
                out = []
                for t in range(fut.shape[1]):
                    state = dyn.img_step(state, fut[:, t])
                    out.append(wm.heads["decoder"](dyn.get_feat(state)[:, None])["image"].mode()[:, 0].float().clamp(0, 1))
            return torch.stack(out, 1)

        base = imagine(ctx)
        effects = []
        for colour, r, c in grid:
            stamped = ctx.clone()
            stamped[:, -1, r : r + PATCH, c : c + PATCH, :] = torch.tensor(COLOURS[colour], device=device)
            effects.append(float(((imagine(stamped) - base) ** 2).mean()))
        row = {"model": name, "windows": len(keep), **sensitivity(np.array(effects)), "most_influential_patch": grid[int(np.argmax(effects))]}
        results.append(row)
        print(row, file=sys.stderr, flush=True)
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("toy", "dreamer"):
        p = sub.add_parser(name)
        p.add_argument("--episodes", required=True, type=Path, nargs="+")
        p.add_argument("--json", type=Path, required=True)
        if name == "toy":
            p.add_argument("--steps", type=int, default=2000)
            p.add_argument("--seeds", type=int, default=3)
            p.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05])
        else:
            p.add_argument("--names", nargs="+", required=True, help="trained world models under --work (or 'pretrained' for the checkpoint)")
            p.add_argument("--work", type=Path, default=Path("/home/poops/work_dreamer_poison"))
            p.add_argument("--checkpoint", type=Path, default=Path("/home/poops/dreamerv3-torch/logdir/walker100k"))
            p.add_argument("--repo", type=Path, default=Path("/home/poops/dreamerv3-torch"))
            p.add_argument("--task", default="dmc_walker_walk")
            p.add_argument("--stride", type=int, default=25)
            p.add_argument("--min-return", type=float, default=200.0)
    args = ap.parse_args()
    toy(args) if args.command == "toy" else dreamer(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
