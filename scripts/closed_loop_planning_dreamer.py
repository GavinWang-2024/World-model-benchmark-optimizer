"""Does a planner that imagines with the optimized world model still act well in the real simulator?

    python scripts/closed_loop_planning_dreamer.py --checkpoint ../dreamerv3-torch/logdir/walker100k --repo ../dreamerv3-torch --episodes 6 --json out.json

The open-loop studies (planning_safety_dreamer.py, policy_ranking_dreamer.py) replay recorded actions. This one closes the loop, which is what a model-based planner does. At every real step it
  1. updates the latent state from the real frame (encoder + posterior),
  2. imagines `--candidates` futures `--plan-horizon` steps long, each driven by the trained actor plus exploration noise (candidate 0 is the noiseless actor),
  3. scores each by the model's own predicted reward and executes the first action of the best one in the real simulator.
Whatever the model gets wrong about the future, the planner acts on. Compared per configuration, on the same simulator seeds (paired):
  * `actor`: the trained actor alone, no imagination (the planner's own fallback: candidate 0);
  * `random_pick`: the same candidates, a random one chosen (shows whether choosing by imagination helps at all);
  * `planner/<configuration>`: choose by the model's imagination, with the optimization applied (baseline, low_rank_0.5, ...).
An optimization is safe for planning if its planner scores about as well as the baseline's; a planner no better than `random_pick` means this model's imagination does not guide the choice, whatever it is.
The same model (with the optimization) also estimates the state from frames; the weight-changing optimizations (low_rank, bf16 autocast) are supported, and so is the Gumbel sampler through its imagination backend.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# name -> (modules, per-module kwargs): the configurations the other Dreamer studies use
CONFIGS: dict[str, tuple[list[str], dict]] = {
    "baseline": ([], {}),
    "gumbel": (["gumbel_sampling"], {}),
    "bf16_autocast": (["precision"], {"precision": {"dtype": "bfloat16"}}),
    "low_rank_0.5": (["low_rank"], {"low_rank": {"rank_fraction": 0.5}}),
    "low_rank_0.25": (["low_rank"], {"low_rank": {"rank_fraction": 0.25}}),
    "low_rank_0.05": (["low_rank"], {"low_rank": {"rank_fraction": 0.05}}),
}


def run_episode(repo, model, actor, mode: str, seed: int, candidates: int, plan_horizon: int, noise: float, max_steps: int) -> float:
    """One real episode. mode: 'actor' | 'random_pick' | 'plan'."""
    import torch

    from worldoptbench.models.dreamer import _autocast, _close, _own

    wm = model._load()
    config = repo.config
    device = torch.device(config.device)
    dyn = wm.dynamics
    backend, dtype = model.imagine_backend, model.autocast_dtype
    generator = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = repo.make_env(seed)
    total, latent, action = 0.0, None, None
    try:
        obs = env.reset()
        for _ in range(max_steps):
            batch = {"image": _own(obs["image"])[None], "is_first": np.array([obs["is_first"]]), "is_terminal": np.array([obs["is_terminal"]])}
            with torch.no_grad(), _autocast(device.type, dtype):
                processed = wm.preprocess(batch)
                latent, _ = dyn.obs_step(latent, action, wm.encoder(processed), processed["is_first"])
                if mode == "actor":
                    action = actor(dyn.get_feat(latent).float()).mode()
                else:
                    stoch = latent["stoch"].expand(candidates, *latent["stoch"].shape[1:]).clone()
                    deter = latent["deter"].expand(candidates, *latent["deter"].shape[1:]).clone()
                    scale = torch.full((candidates, 1), noise, device=device)
                    scale[0] = 0.0  # candidate 0 is the noiseless actor
                    score = torch.zeros(candidates, device=device)
                    first = None
                    for h in range(plan_horizon):
                        feat = dyn.get_feat({"stoch": stoch, "deter": deter})
                        a = (actor(feat.float()).mode() + scale * torch.randn(candidates, config.num_actions, device=device, generator=generator)).clamp(-1.0, 1.0)
                        first = a if first is None else first
                        if backend is not None:
                            prior = backend(wm, stoch, deter, a[:, None, :])
                            stoch, deter = prior["stoch"][:, 0], prior["deter"][:, 0]
                        else:
                            state = dyn.img_step({"stoch": stoch, "deter": deter}, a)
                            stoch, deter = state["stoch"], state["deter"]
                        score = score + wm.heads["reward"](dyn.get_feat({"stoch": stoch, "deter": deter})).mode().float().reshape(-1)
                    best = int(rng.integers(candidates)) if mode == "random_pick" else int(torch.argmax(score))
                    action = first[best : best + 1]
            obs, reward, done, _info = env.step({"action": action[0].float().cpu().numpy().astype(np.float32)})
            total += float(reward)
            if done:
                break
    finally:
        _close(env)
    return total


def paired_interval(a: list[float], b: list[float], resamples: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean of a - b over the same seeds, with a 95% bootstrap interval over episodes."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(resamples)])
    return {"mean": float(diff.mean()), "low": float(np.percentile(means, 2.5)), "high": float(np.percentile(means, 97.5))}


def summarize(results: dict[str, list[float]]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    base = results.get("planner/baseline")
    for label, returns in results.items():
        row: dict = {"mean": float(np.mean(returns)), "std": float(np.std(returns)), "n": len(returns)}
        if base is not None and label != "planner/baseline":
            row["vs_baseline_planner"] = paired_interval(returns, base)
        if label.startswith("planner/") and "random_pick" in results:
            row["vs_random_pick"] = paired_interval(returns, results["random_pick"])
        if label.startswith("planner/") and "actor" in results:
            row["vs_actor"] = paired_interval(returns, results["actor"])
        out[label] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--candidates", type=int, default=32)
    ap.add_argument("--plan-horizon", type=int, default=10, help="imagined steps per candidate (20 steps = 1 s)")
    ap.add_argument("--noise", type=float, default=0.5, help="exploration noise added to the actor for candidates 1..N-1")
    ap.add_argument("--seed-offset", type=int, default=70_000)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--configs", nargs="*", default=["baseline", "low_rank_0.25", "low_rank_0.05"], choices=list(CONFIGS))
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel
    from worldoptbench.models.dreamer_policy import load_actor
    from worldoptbench.stack import OptimizationStack

    repo = DreamerRepo(args.repo, task=args.task)
    limit = args.max_steps or repo.max_steps
    seeds = [args.seed_offset + 1000 * i for i in range(args.episodes)]
    results: dict[str, list[float]] = {}

    def play(label: str, config_name: str, mode: str) -> None:
        modules, kwargs = CONFIGS[config_name]
        model = DreamerWorldModel(repo, args.checkpoint)
        stack = OptimizationStack(model, modules, module_kwargs=kwargs)
        if stack.skipped:
            print(f"{label}: skipped {[(s.name, s.reason) for s in stack.skipped]}", file=sys.stderr)
            return
        stack.apply()
        try:
            actor = load_actor(repo, args.checkpoint, model._load())
            t = time.perf_counter()
            results[label] = [run_episode(repo, model, actor, mode, s, args.candidates, args.plan_horizon, args.noise, limit) for s in seeds]
        finally:
            stack.restore()
        print(f"{label}: returns {[round(r) for r in results[label]]}, mean {np.mean(results[label]):.0f} ({time.perf_counter() - t:.0f}s)", file=sys.stderr, flush=True)

    play("actor", "baseline", "actor")
    play("random_pick", "baseline", "random_pick")
    for name in args.configs:
        play(f"planner/{name}", name, "plan")

    summary = summarize(results)
    for label, row in summary.items():
        extra = "" if "vs_baseline_planner" not in row else f"; against the baseline planner {row['vs_baseline_planner']['mean']:+.0f} (95% {row['vs_baseline_planner']['low']:+.0f} to {row['vs_baseline_planner']['high']:+.0f})"
        print(f"{label:24s} mean return {row['mean']:.0f}{extra}", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps({"checkpoint": str(args.checkpoint), "episodes": args.episodes, "candidates": args.candidates, "plan_horizon": args.plan_horizon, "noise": args.noise,
                                         "seeds": seeds, "returns": results, "summary": summary}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
