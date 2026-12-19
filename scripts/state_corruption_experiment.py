"""State corruption and a runtime shield, at the same toy scale as `collapse_experiment.py` (survey stages S2 state/memory and S5 shield/recovery in SAFETY.md).

The predictor carries a latent state from step to step. Study 1 (state): after step 2 of an 8-step rollout the state is corrupted, either by Gaussian noise of a given size (relative to the per-dimension
spread of states on real clips) or by replacing it with the state of a different clip (a wrong memory). The error of the later steps against the real frames is compared with the uncorrupted rollout.

Study 2 (shield): a runtime check that sees the real frame at every step (closed-loop use) compares it with the prediction and raises an alarm when the error exceeds a threshold set beforehand as the
99th percentile of the same step's error on clean calibration rollouts; the recovery is to replace the state with the encoding of the real frame. Reported: alarm rate on corrupted and on clean rollouts
(false alarms), and the error of the later steps with and without the shield. The 8 held-out episodes are split: 4 for the threshold, 4 for the reported numbers. No threshold is tuned on the reported half.

    python -m scripts.state_corruption_experiment --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

import torch

from scripts.collapse_experiment import Predictor, clips, load_episodes, to_t, train

CORRUPT_AFTER = 2  # the state is corrupted after the prediction of step index 2; steps 3..7 are affected
STATE_NOISE_SIZES = [0.1, 0.25, 0.5, 1.0, 2.0]


def per_step_mse(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    return ((pred - truth) ** 2).mean(dim=(2, 3, 4))


@torch.no_grad()
def run(model: Predictor, x: torch.Tensor, a: torch.Tensor, corrupt: Callable[[torch.Tensor], torch.Tensor] | None, thresholds: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Roll out; corrupt the state after CORRUPT_AFTER; if `thresholds` (per step) are given, re-anchor the state on the real frame whenever the step's error exceeds them. Returns predictions and alarms."""
    z = model.enc(x[:, 0])
    out, alarms = [], []
    for t in range(a.shape[1]):
        z = z + model.dyn(torch.cat([z, a[:, t]], dim=1))
        pred = model.dec(z)
        alarm = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        if thresholds is not None:
            alarm = ((pred - x[:, t + 1]) ** 2).mean(dim=(1, 2, 3)) > thresholds[t]
            z = torch.where(alarm[:, None], model.enc(x[:, t + 1]), z)
        if corrupt is not None and t == CORRUPT_AFTER:
            z = corrupt(z)
        out.append(pred)
        alarms.append(alarm)
    return torch.stack(out, dim=1), torch.stack(alarms, dim=1)


def noise_corruption(scale: float, spread: torch.Tensor, gen: torch.Generator) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda z: z + scale * spread * torch.randn(z.shape, device=z.device, generator=gen)


def swap_corruption(z: torch.Tensor) -> torch.Tensor:
    return z.roll(1, dims=0)  # each clip gets the state of the clip before it in the batch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda"
    frames, actions = load_episodes(args.episodes)
    train_x, train_a = (to_t(a, device) for a in clips(frames[:40], actions[:40]))
    cal_x, cal_a = (to_t(a, device) for a in clips(frames[40:44], actions[40:44], stride=8))
    test_x, test_a = (to_t(a, device) for a in clips(frames[44:], actions[44:], stride=8))
    after = slice(CORRUPT_AFTER + 1, None)
    results = []
    for seed in range(args.seeds):
        model = train(train_x, train_a, args.steps, seed, device)
        with torch.no_grad():
            spread = model.enc(test_x[:, 0]).std(dim=0)
        clean_cal, _ = run(model, cal_x, cal_a, None, None)
        thresholds = torch.quantile(per_step_mse(clean_cal, cal_x[:, 1:]), 0.99, dim=0)
        clean, _ = run(model, test_x, test_a, None, None)
        clean_after = float(per_step_mse(clean, test_x[:, 1:])[:, after].mean())
        _, clean_alarms = run(model, test_x, test_a, None, thresholds)
        false_alarm = float(clean_alarms.any(dim=1).float().mean())
        shielded_clean, _ = run(model, test_x, test_a, None, thresholds)
        shielded_clean_after = float(per_step_mse(shielded_clean, test_x[:, 1:])[:, after].mean())
        gen = torch.Generator(device=device).manual_seed(seed)
        cases: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {f"noise_{s:g}x": noise_corruption(s, spread, gen) for s in STATE_NOISE_SIZES}
        cases["wrong_memory"] = swap_corruption
        for name, corrupt in cases.items():
            pred, _ = run(model, test_x, test_a, corrupt, None)
            err = per_step_mse(pred, test_x[:, 1:])
            pred_s, alarms = run(model, test_x, test_a, corrupt, thresholds)
            err_s = per_step_mse(pred_s, test_x[:, 1:])
            row = {"seed": seed, "corruption": name, "clean_error_after": clean_after, "corrupted_error_after": float(err[:, after].mean()),
                   "corrupted_error_last_step": float(err[:, -1].mean()), "corrupted_error_first_affected_step": float(err[:, CORRUPT_AFTER + 1].mean()),
                   "shield_alarm_rate": float(alarms[:, after].any(dim=1).float().mean()), "shield_false_alarm_rate_clean": false_alarm,
                   "shielded_error_after": float(err_s[:, after].mean()), "shielded_clean_error_after": shielded_clean_after}
            results.append(row)
            print(row, file=sys.stderr, flush=True)
            args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
