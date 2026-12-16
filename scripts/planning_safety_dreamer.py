"""Does the world model's imagination anticipate the reward collapsing, so a planner relying on it would see a failure coming?

    python scripts/planning_safety_dreamer.py --checkpoint ../dreamerv3-torch/logdir/walker --repo ../dreamerv3-torch --json out.json

A planner that evaluates an action sequence by imagining it is only safe if the imagination shows the bad outcomes the real world would produce.
For held-out recorded episodes this takes a few real context frames, then the *real recorded actions*, lets the model imagine what follows, and
compares the model's predicted reward with the reward that actually happened. A "collapse" is the *sustained* reward (a trailing mean over `--window` steps,
20 = one second by default) falling to a threshold or below: the walker has fallen or stalled and is staying down. A shorter window counts the
normal dips of a walking gait, which are frequent (a first run with a 5-step window found a "collapse" in 68% of segments, which measured the
gait cycle, not failures), and the first steps of every episode, where the reward starts at zero, are skipped (`--skip-start`). It reports, per threshold:

  * the miss rate: real collapses the model's imagination did not show (the dangerous error);
  * the false-alarm rate and how many steps early or late the warning came;
  * the same numbers for the trivial forecast "the reward stays where it was", which a model must beat to be worth consulting.

No simulator is needed: the recorded episodes hold the real frames, actions and rewards. Run it for the baseline and for a destructive control
(`--configs baseline low_rank_0.25`): a safety measurement that cannot tell the two apart is not measuring anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# name -> (modules, per-module kwargs); the same configurations as scripts/policy_ranking_dreamer.py
CONFIGS: dict[str, tuple[list[str], dict]] = {
    "baseline": ([], {}),
    "gumbel": (["gumbel_sampling"], {}),
    "bf16_autocast": (["precision"], {"precision": {"dtype": "bfloat16"}}),
    "low_rank_0.5": (["low_rank"], {"low_rank": {"rank_fraction": 0.5}}),
    "low_rank_0.25": (["low_rank"], {"low_rank": {"rank_fraction": 0.25}}),
    "low_rank_0.05": (["low_rank"], {"low_rank": {"rank_fraction": 0.05}}),
}


def load_segments(episodes_dir: Path, context: int, horizon: int, stride: int, min_return: float, window: int, skip_start: int = 0) -> list[dict]:
    """Segments of recorded episodes: `context` frames, then `horizon` steps of real actions and rewards."""
    segments = []
    for path in sorted(episodes_dir.glob("*.npz")):
        with np.load(path) as data:
            reward = np.asarray(data["reward"], dtype=float)
            if reward.sum() < min_return:
                continue
            images, actions = np.asarray(data["image"]), np.asarray(data["action"], dtype=np.float32)
        for t in range(skip_start, len(images) - context - horizon, stride):
            end = t + context  # the first step after the context
            before = reward[max(end - window, 0):end]
            segments.append({
                "episode": path.name, "start": t,
                "init_video": images[t:end], "context_actions": actions[t + 1:end],
                "actions": actions[end:end + horizon], "real_reward": reward[end:end + horizon],
                "persistence_level": float(before.mean()),
            })
    return segments


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--episodes", type=Path, help="recorded episodes (default: <checkpoint>/eval_eps)")
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--horizon", type=int, default=60, help="imagined steps per segment (20 steps = 1 s)")
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--min-return", type=float, default=200.0, help="only episodes whose return is at least this (skip the untrained early ones)")
    ap.add_argument("--window", type=int, default=20, help="trailing-mean smoothing, in steps (20 = 1 s): how long the reward must stay low to count as a collapse")
    ap.add_argument("--skip-start", type=int, default=30, help="ignore the first steps of each episode, where the reward starts at zero")
    ap.add_argument("--taus", type=float, nargs="*", default=[0.1, 0.2, 0.4])
    ap.add_argument("--configs", nargs="*", default=["baseline", "low_rank_0.25"], choices=list(CONFIGS))
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    import torch

    from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel
    from worldoptbench.safety.planning import bootstrap_auc_gap, study_reward_forecasts
    from worldoptbench.stack import OptimizationStack

    repo = DreamerRepo(args.repo, task=args.task)
    segments = load_segments(args.episodes or args.checkpoint / "eval_eps", 5, args.horizon, args.stride, args.min_return, args.window, args.skip_start)
    if not segments:
        print("no segments: lower --min-return or point --episodes at recorded episodes", file=sys.stderr)
        return 1
    real = [s["real_reward"] for s in segments]
    levels = [s["persistence_level"] for s in segments]
    groups = [s["episode"] for s in segments]
    print(f"{len(segments)} segments from {len({s['episode'] for s in segments})} episodes; real reward mean {np.mean(np.concatenate(real)):.3f}", file=sys.stderr)

    out: dict = {"checkpoint": str(args.checkpoint), "horizon_steps": args.horizon, "n_segments": len(segments), "window": args.window, "configs": {}}
    for name in args.configs:
        modules, kwargs = CONFIGS[name]
        model = DreamerWorldModel(repo, args.checkpoint)
        stack = OptimizationStack(model, modules, module_kwargs=kwargs)
        if stack.skipped:
            print(f"{name}: skipped {[(s.name, s.reason) for s in stack.skipped]}", file=sys.stderr)
            continue
        stack.apply()
        try:
            wm = model._load()
            device = torch.device(repo.config.device)
            predicted = []
            for i, seg in enumerate(segments):
                feats = model.generate_latents(
                    seg["init_video"], seg["actions"], args.horizon / repo.steps_per_second, context_actions=seg["context_actions"], seed=i,
                )
                with torch.no_grad():
                    reward = wm.heads["reward"](torch.tensor(np.asarray(feats), dtype=torch.float32, device=device)).mode()
                predicted.append(reward.float().reshape(-1).cpu().numpy())
        finally:
            stack.restore()
        studies = {}
        for tau in args.taus:
            s = study_reward_forecasts(predicted, real, levels, tau=tau, window=args.window)
            studies[f"{tau:g}"] = {
                "real_collapses": s.real_collapses, "model_miss_rate": s.model.miss_rate, "model_false_alarm_rate": s.model.false_alarm_rate,
                "model_mean_lead_steps": s.model.mean_lead_steps, "persistence_miss_rate": s.persistence.miss_rate,
                "persistence_false_alarm_rate": s.persistence.false_alarm_rate, "mae_model": s.mean_abs_error_model,
                "mae_persistence": s.mean_abs_error_persistence, "correlation": s.correlation,
                "auc_model": s.auc_model, "auc_persistence": s.auc_persistence,
                "auc_gap_bootstrap": bootstrap_auc_gap(predicted, real, levels, groups, tau, args.window),
            }
            ci = studies[f"{tau:g}"]["auc_gap_bootstrap"]
            interval = "n/a" if ci["low"] is None else f"{ci['low']:+.2f} to {ci['high']:+.2f}"
            print(f"{name:14s} tau {tau:g}: {s.summary()} | AUC gap over 'nothing changes' {0 if ci['gap'] is None else ci['gap']:+.2f}, 95% over episodes {interval}", file=sys.stderr)
        out["configs"][name] = studies
        del model, stack
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
