"""Wrong-memory detection by shadow re-estimation, on the trained DreamerV3 walker model.

The surprise signals of `state_surprise.py` read the real frame against the maintained state and could not separate a swapped state from a clean one: the swapped state is a plausible pose. What a swapped
state cannot match is the recent history. Here a shadow filter re-estimates the state from scratch at each step: it observes only the last K real frames (K = 5, the context length; first action zeroed, as in
the context phase) and its recurrent state is compared with the maintained one:

* shadow_state: squared distance between the maintained deterministic state and the shadow's, at the step;
* shadow_frame: squared error between the frame the maintained state decodes and the frame the shadow's state decodes.

A clean maintained state, which has seen the whole history, is close to the shadow's state; a state swapped in from another window is not. Scoring and conformal thresholds as in `state_surprise.py` (medians
from the first half of the calibration windows, split-conformal alpha = 0.05 on the second half; the combination with the pixel-error shield uses alpha / 2 each). K was fixed before running.

    python scripts/state_shadow.py --checkpoint ../dreamerv3-torch/logdir/walker100k --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CORRUPT_AFTER = 3
SIGNALS = ("pixel", "shadow_state", "shadow_frame")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--repo", type=Path, default=Path("/home/poops/dreamerv3-torch"))
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--min-return", type=float, default=200.0)
    ap.add_argument("--shadow-frames", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    import torch

    from scripts.state_corruption_dreamer import windows
    from scripts.state_surprise import evaluate
    from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel, _observe_core

    repo = DreamerRepo(args.repo, task=args.task)
    wm = DreamerWorldModel(repo, args.checkpoint)._load()
    dyn = wm.dynamics
    device = torch.device(repo.config.device)
    cal, test = windows(args.episodes, args.stride, args.min_return)
    k = args.shadow_frames
    print(f"calibration windows {len(cal['ctx'])}, test windows {len(test['ctx'])}", file=sys.stderr, flush=True)

    def tens(a: np.ndarray, scale: float = 1.0) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=device) / scale

    @torch.no_grad()
    def run(data: dict[str, np.ndarray], seed: int, corrupt: Any, spread: list[Any] | None) -> tuple[dict[str, np.ndarray], list[Any]]:
        ctx, prev, fut, real = tens(data["ctx"], 255.0), tens(data["prev"]), tens(data["fut"]), tens(data["real"], 255.0)
        # the frames and actions the shadow may use: the context, then the real future frames
        all_frames = torch.cat([ctx, real], 1)
        all_actions = torch.cat([prev, fut], 1)
        n_ctx = ctx.shape[1]
        scores: dict[str, list[Any]] = {name: [] for name in SIGNALS}
        deters = []
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            stoch, deter = _observe_core(wm, ctx, prev)
            state = {"stoch": stoch, "deter": deter}
            for t in range(fut.shape[1]):
                state = dyn.img_step(state, fut[:, t])
                pred = wm.heads["decoder"](dyn.get_feat(state)[:, None])["image"].mode()[:, 0].float().clamp(0, 1)
                end = n_ctx + t + 1  # frames up to and including real[t]
                frames = all_frames[:, end - k : end]
                acts = all_actions[:, end - k : end].clone()
                acts[:, 0] = 0.0
                s_stoch, s_deter = _observe_core(wm, frames, acts)
                shadow_pred = wm.heads["decoder"](dyn.get_feat({"stoch": s_stoch, "deter": s_deter})[:, None])["image"].mode()[:, 0].float().clamp(0, 1)
                scores["pixel"].append(((pred - real[:, t]) ** 2).mean(dim=(1, 2, 3)))
                scores["shadow_state"].append(((state["deter"] - s_deter) ** 2).mean(-1))
                scores["shadow_frame"].append(((pred - shadow_pred) ** 2).mean(dim=(1, 2, 3)))
                deters.append(state["deter"].clone())
                if corrupt is not None and t == CORRUPT_AFTER:
                    state = corrupt(state, spread[t] if spread else None)
        return {name: torch.stack(v, 1).cpu().numpy() for name, v in scores.items()}, deters

    results = []
    for seed in range(args.seeds):
        cal_scores, cal_deters = run(cal, seed, None, None)
        spread = [d.std(dim=0) for d in cal_deters]
        gen = torch.Generator(device=device).manual_seed(seed)

        def noise(scale: float, gen: torch.Generator = gen) -> Any:
            return lambda s, sp: {"stoch": s["stoch"], "deter": s["deter"] + scale * sp * torch.randn(s["deter"].shape, device=device, generator=gen)}

        cases: dict[str, Any] = {
            "wrong_memory": lambda s, _sp: {"stoch": s["stoch"].roll(1, dims=0), "deter": s["deter"].roll(1, dims=0)},
            "deter_noise_1x": noise(1.0),
            "deter_noise_2x": noise(2.0),
        }
        clean_scores, _ = run(test, seed, None, None)
        corrupted = {name: run(test, seed, fn, spread)[0] for name, fn in cases.items()}
        row = {"seed": seed, "test_windows": len(test["ctx"]), "max": evaluate(cal_scores, clean_scores, corrupted, agg="max", signals=SIGNALS)}
        results.append(row)
        print(json.dumps(row)[:500], file=sys.stderr, flush=True)
    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
