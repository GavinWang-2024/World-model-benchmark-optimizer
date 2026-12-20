"""A memory-update gate: replace the maintained state by the shadow's re-estimate when the shadow check alarms. Trained DreamerV3 walker model.

`state_shadow.py` found that the distance between the maintained state and a state re-estimated from the last 5 real frames flags a swapped state (wrong memory) in about 70% of windows. Here the check is
used online. At every step the score (squared distance between the maintained deterministic state and the shadow's) is divided by its median over the first half of the calibration windows at that step; if
the ratio exceeds a threshold, the maintained state is replaced by the shadow's (stochastic and deterministic parts) before the next imagined step. The threshold is the split-conformal quantile
(per-step false alarm rate `--step-alpha`, 0.01) of the ratios of the second half of the calibration windows, pooled over steps. Modes:

* none: the maintained state is never touched (error caused by the corruption is left in);
* gate: the replacement above;
* once: the replacement happens only at a window's first alarm; afterwards the model imagines on its own again (does imagination continue well after a repair?);
* always: the maintained state is replaced by the shadow's at every step (the trivial baseline: if this is best, the gate adds nothing over simply running the 5-frame filter).

Error is the pixel MSE of the imagined frame against the real frame, averaged over the steps after the corruption (step 3). "Added error removed" = (none - mode) / (none - clean-none) on the corrupted windows.
Gate cost is the same ratio measured on clean windows: error of the mode minus error of none, over the clean none error.

    python scripts/state_gate.py --checkpoint ../dreamerv3-torch/logdir/walker100k --episodes DIR [DIR ...] --json out.json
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
MODES = ("none", "gate", "once", "always")


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float("inf") if k > n else float(np.sort(scores)[k - 1])


def removed_fraction(none: float, mode: float, clean: float) -> float:
    """Share of the error the corruption added that the mode took away."""
    added = none - clean
    return float("nan") if added <= 0 else (none - mode) / added


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--repo", type=Path, default=Path("/home/poops/dreamerv3-torch"))
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--min-return", type=float, default=200.0)
    ap.add_argument("--shadow-frames", type=int, default=5)
    ap.add_argument("--step-alpha", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    import torch

    from scripts.state_corruption_dreamer import windows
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
    def run(data: dict[str, np.ndarray], seed: int, corrupt: Any, spread: list[Any] | None, mode: str, medians: np.ndarray | None, threshold: float) -> dict[str, np.ndarray]:
        ctx, prev, fut, real = tens(data["ctx"], 255.0), tens(data["prev"]), tens(data["fut"]), tens(data["real"], 255.0)
        all_frames = torch.cat([ctx, real], 1)
        all_actions = torch.cat([prev, fut], 1)
        n_ctx = ctx.shape[1]
        errors: list[Any] = []
        scores: list[Any] = []
        alarms: list[Any] = []
        fired = torch.zeros(ctx.shape[0], dtype=torch.bool, device=device)
        deters: list[Any] = []
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            stoch, deter = _observe_core(wm, ctx, prev)
            state = {"stoch": stoch, "deter": deter}
            for t in range(fut.shape[1]):
                state = dyn.img_step(state, fut[:, t])
                pred = wm.heads["decoder"](dyn.get_feat(state)[:, None])["image"].mode()[:, 0].float().clamp(0, 1)
                errors.append(((pred - real[:, t]) ** 2).mean(dim=(1, 2, 3)))
                end = n_ctx + t + 1
                acts = all_actions[:, end - k : end].clone()
                acts[:, 0] = 0.0
                s_stoch, s_deter = _observe_core(wm, all_frames[:, end - k : end], acts)
                score = ((state["deter"] - s_deter) ** 2).mean(-1)
                scores.append(score)
                deters.append(state["deter"].clone())
                if mode == "always":
                    alarm = torch.ones_like(score, dtype=torch.bool)
                elif mode in ("gate", "once") and medians is not None:
                    alarm = (score / float(max(medians[t], 1e-12))) > threshold
                    if mode == "once":
                        alarm = alarm & ~fired
                    fired = fired | alarm
                else:
                    alarm = torch.zeros_like(score, dtype=torch.bool)
                alarms.append(alarm)
                if mode != "none":
                    m = alarm[:, None]
                    state = {"stoch": torch.where(alarm[:, None, None], s_stoch, state["stoch"]), "deter": torch.where(m, s_deter, state["deter"])}
                if corrupt is not None and t == CORRUPT_AFTER:
                    state = corrupt(state, spread[t] if spread else None)
        return {
            "error": torch.stack(errors, 1).cpu().numpy(),
            "score": torch.stack(scores, 1).cpu().numpy(),
            "alarm": torch.stack(alarms, 1).cpu().numpy(),
            "fired": fired.cpu().numpy(),
            "deter": torch.stack(deters, 0).cpu().numpy(),
        }

    def after(a: np.ndarray) -> float:
        return float(a[:, CORRUPT_AFTER + 1 :].mean())

    results = []
    for seed in range(args.seeds):
        cal_run = run(cal, seed, None, None, "none", None, 0.0)
        n = len(cal_run["score"]) // 2
        medians = np.median(cal_run["score"][:n], axis=0)
        ratios = cal_run["score"][n:] / np.maximum(medians, 1e-12)
        threshold = conformal_threshold(ratios.reshape(-1), args.step_alpha)
        spread = [torch.tensor(cal_run["deter"][t], device=device).std(dim=0) for t in range(cal_run["deter"].shape[0])]
        gen = torch.Generator(device=device).manual_seed(seed)

        def noise(scale: float, gen: torch.Generator = gen) -> Any:
            return lambda s, sp: {"stoch": s["stoch"], "deter": s["deter"] + scale * sp * torch.randn(s["deter"].shape, device=device, generator=gen)}

        cases: dict[str, Any] = {
            "wrong_memory": lambda s, _sp: {"stoch": s["stoch"].roll(1, dims=0), "deter": s["deter"].roll(1, dims=0)},
            "deter_noise_1x": noise(1.0),
            "deter_noise_2x": noise(2.0),
        }
        clean = {m: run(test, seed, None, None, m, medians, threshold) for m in MODES}
        clean_err = {m: after(clean[m]["error"]) for m in MODES}
        row: dict[str, Any] = {
            "seed": seed,
            "test_windows": len(test["ctx"]),
            "threshold_ratio": threshold,
            "clean": {m: {"error": clean_err[m], "cost_vs_none": clean_err[m] / clean_err["none"] - 1.0, "alarm_rate_after": float(clean[m]["alarm"][:, CORRUPT_AFTER + 1 :].mean()), "windows_fired": float(clean[m]["fired"].mean())} for m in MODES},
            "corruptions": {},
        }
        for name, fn in cases.items():
            out = {m: run(test, seed, fn, spread, m, medians, threshold) for m in MODES}
            err = {m: after(out[m]["error"]) for m in MODES}
            row["corruptions"][name] = {
                m: {
                    "error": err[m],
                    "removed_fraction": removed_fraction(err["none"], err[m], clean_err["none"]),
                    "alarm_rate_after": float(out[m]["alarm"][:, CORRUPT_AFTER + 1 :].mean()),
                    "windows_fired": float(out[m]["fired"].mean()),
                }
                for m in MODES
            }
            row["corruptions"][name]["none"]["added_error_vs_clean"] = err["none"] / clean_err["none"] - 1.0
        results.append(row)
        print(json.dumps(row)[:900], file=sys.stderr, flush=True)
    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
