"""Record fresh episodes of a trained Dreamer walker in the real simulator, in the .npz layout the other studies read.

    python scripts/record_episodes_dreamer.py --checkpoint ../dreamerv3-torch/logdir/walker100k --repo ../dreamerv3-torch --out <new dir> --episodes 24

The planning-safety study (scripts/planning_safety_dreamer.py) used 8 and 5 recorded episodes, which leaves its confidence intervals wide. This records more. Episodes are played by the trained actor with a
mix of exploration noise levels (so some fall or stall, which is what a collapse needs), each on its own simulator seed, from a range of seeds that the earlier studies did not use (`--seed-offset`).
Layout, as dreamerv3-torch writes it: step t holds the frame seen at t, the action that led to it (zeros at t=0) and the reward received arriving there (0 at t=0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NOISE_LEVELS = (0.0, 0.2, 0.5, 0.8)  # cycled over episodes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--out", required=True, type=Path, help="a NEW directory for the episodes (kept outside the repository)")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--seed-offset", type=int, default=50_000)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    import torch

    from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel, _close, _own
    from worldoptbench.models.dreamer_policy import PolicyActor, PolicySpec, load_actor

    repo = DreamerRepo(args.repo, task=args.task)
    wm = DreamerWorldModel(repo, args.checkpoint)._load()
    actor = load_actor(repo, args.checkpoint, wm)
    config = repo.config
    device = torch.device(config.device)
    dyn = wm.dynamics
    for index in range(args.episodes):
        noise = NOISE_LEVELS[index % len(NOISE_LEVELS)]
        spec = PolicySpec(f"noise_{noise}", "noise", noise) if noise else PolicySpec("actor", "actor")
        env = repo.make_env(args.seed_offset + 1000 * index)
        policy = PolicyActor(actor, spec, config.num_actions, device, args.seed_offset + index)
        images, actions, rewards = [], [], []
        latent, action = None, None
        try:
            obs = env.reset()
            images.append(np.array(obs["image"])), actions.append(np.zeros(config.num_actions, np.float32)), rewards.append(0.0)
            for _ in range(repo.max_steps):
                batch = {"image": _own(obs["image"])[None], "is_first": np.array([obs["is_first"]]), "is_terminal": np.array([obs["is_terminal"]])}
                with torch.no_grad():
                    processed = wm.preprocess(batch)
                    latent, _ = dyn.obs_step(latent, action, wm.encoder(processed), processed["is_first"])
                    action = policy.act(dyn.get_feat(latent))
                act = action[0].cpu().numpy().astype(np.float32)
                obs, reward, done, _info = env.step({"action": act})
                images.append(np.array(obs["image"])), actions.append(act), rewards.append(float(reward))
                if done:
                    break
        finally:
            _close(env)
        np.savez_compressed(args.out / f"ep{index:03d}_noise{noise}.npz", image=np.stack(images), action=np.stack(actions), reward=np.array(rewards, dtype=np.float32))
        print(f"episode {index}: noise {noise}, {len(images)} frames, return {sum(rewards):.0f}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
