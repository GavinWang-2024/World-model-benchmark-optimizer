"""A split-conformal version of the state monitor, and a combined detector that uses both partly independent signals (survey sections 6.5 and 9.2).

`state_monitor.py` found that the latent-state monitor separates noise corruption from clean windows almost perfectly (AUROC about 1.0) but its alarm threshold, fitted on the same windows as the
covariance, gave 25 to 44% false alarms; and that the two detectors are complementary (the state monitor sees noise, the error shield sees a wrong memory). Here:

* the calibration windows are split by episode order into two halves: the first fits the monitors (mean and shrunk covariance of states per step, mean error per step); the second sets the thresholds;
* each detector's window score is the largest, over the steps from the corruption on, of its per-step value divided by that step's mean on the fitting half;
* the threshold for level alpha is the split-conformal quantile (the ceil((n + 1)(1 - alpha))-th smallest of the n clean calibration scores), which bounds the false-alarm rate on exchangeable clean windows by alpha;
* the combined detector alarms when either detector exceeds its own threshold at level alpha / 2 (a union bound, so its false-alarm rate is still at most alpha);
* detection latency is the number of steps after the corruption at which the first alarm fires.

Windows from the same episode overlap and are not exchangeable, so the bound is approximate; the clean test windows come from other episodes and measure the false-alarm rate directly.

    python -m scripts.state_monitor_conformal toy --episodes DIR [DIR ...] --json out.json
    python scripts/state_monitor_conformal.py dreamer --checkpoint ../dreamerv3-torch/logdir/walker100k --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALPHA = 0.05


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest calibration score (infinite if n is too small for that level)."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(np.sort(scores)[k - 1])


def ratios(per_step: torch.Tensor, reference: torch.Tensor, first: int) -> np.ndarray:
    """Per-step score divided by the reference (fitting-half mean) of that step, from step `first` on: (N, T - first)."""
    return (per_step[:, first:] / reference[first:]).cpu().numpy()


def study(cal_fit: dict, cal_conf: dict, clean: dict, corrupted: dict[str, dict], first: int, alpha: float = ALPHA) -> dict:
    """Each argument holds per-step `error` (N, T) and `state` scores (N, T) as arrays already turned into ratios (N, steps); returns alarm rates and latencies per corruption."""
    thr_state_a, thr_err_a = (conformal_threshold(cal_conf[k].max(axis=1), alpha) for k in ("state", "error"))
    thr_state_h, thr_err_h = (conformal_threshold(cal_conf[k].max(axis=1), alpha / 2) for k in ("state", "error"))

    def alarms(data: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for name, steps in {"state monitor": (data["state"] > thr_state_a,), "error shield": (data["error"] > thr_err_a,), "combined": (data["state"] > thr_state_h, data["error"] > thr_err_h)}.items():
            hit = np.logical_or.reduce(steps)
            fired = hit.any(axis=1)
            latency = np.where(fired, hit.argmax(axis=1), -1)
            out[name] = (fired, latency)
        return out

    def summarise(data: dict) -> dict:
        res = {}
        for name, (fired, latency) in alarms(data).items():
            res[name] = {"alarm_rate": float(fired.mean()), "median_latency_steps": float(np.median(latency[fired])) if fired.any() else None}
        return res

    return {"alpha": alpha, "thresholds": {"state": thr_state_a, "error": thr_err_a, "state_half_alpha": thr_state_h, "error_half_alpha": thr_err_h},
            "clean_test": summarise(clean), "corruptions": {k: summarise(v) for k, v in corrupted.items()}, "calibration_windows": len(cal_conf["state"])}


def toy(args: argparse.Namespace) -> list[dict]:
    from scripts.collapse_experiment import clips, load_episodes, to_t, train
    from scripts.state_corruption_experiment import CORRUPT_AFTER as FIRST_AFFECTED
    from scripts.state_corruption_experiment import (
        STATE_NOISE_SIZES,
        noise_corruption,
        per_step_mse,
        swap_corruption,
    )
    from scripts.state_monitor import fit_monitor, monitor_scores

    device = "cuda"
    frames, actions = load_episodes(args.episodes)
    train_x, train_a = (to_t(a, device) for a in clips(frames[:40], actions[:40]))
    fit_x, fit_a = (to_t(a, device) for a in clips(frames[40:42], actions[40:42], stride=8))
    conf_x, conf_a = (to_t(a, device) for a in clips(frames[42:44], actions[42:44], stride=8))
    test_x, test_a = (to_t(a, device) for a in clips(frames[44:], actions[44:], stride=8))

    @torch.no_grad()
    def rollout(model: Any, x: torch.Tensor, a: torch.Tensor, corrupt: Callable[[torch.Tensor], torch.Tensor] | None) -> tuple[torch.Tensor, torch.Tensor]:
        z = model.enc(x[:, 0])
        preds, states = [], []
        for t in range(a.shape[1]):
            z = z + model.dyn(torch.cat([z, a[:, t]], dim=1))
            preds.append(model.dec(z))
            if corrupt is not None and t == FIRST_AFFECTED:
                z = corrupt(z)
            states.append(z)
        pred = torch.stack(preds, 1)
        return per_step_mse(pred, x[:, 1:]), torch.stack(states, 1)

    results = []
    for seed in range(args.seeds):
        model = train(train_x, train_a, args.steps, seed, device)
        err_fit, st_fit = rollout(model, fit_x, fit_a, None)
        mean, inv = fit_monitor(st_fit)
        ref_state, ref_err = monitor_scores(st_fit, mean, inv).mean(dim=0), err_fit.mean(dim=0)

        def pack(x: torch.Tensor, a: torch.Tensor, corrupt: Callable[[torch.Tensor], torch.Tensor] | None, mean: torch.Tensor = mean, inv: torch.Tensor = inv, ref_state: torch.Tensor = ref_state, ref_err: torch.Tensor = ref_err, model: Any = model) -> dict:
            err, st = rollout(model, x, a, corrupt)
            return {"state": ratios(monitor_scores(st, mean, inv), ref_state, FIRST_AFFECTED), "error": ratios(err, ref_err, FIRST_AFFECTED)}

        gen = torch.Generator(device=device).manual_seed(seed)
        spread = model.enc(test_x[:, 0]).std(dim=0)
        cases: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {f"noise_{s:g}x": noise_corruption(s, spread, gen) for s in STATE_NOISE_SIZES}
        cases["wrong_memory"] = swap_corruption
        res = study(pack(fit_x, fit_a, None), pack(conf_x, conf_a, None), pack(test_x, test_a, None), {k: pack(test_x, test_a, fn) for k, fn in cases.items()}, FIRST_AFFECTED)
        results.append({"model": "toy", "seed": seed, "test_windows": len(test_x), **res})
        print(results[-1], file=sys.stderr, flush=True)
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def dreamer(args: argparse.Namespace) -> list[dict]:
    from scripts.state_corruption_dreamer import windows
    from scripts.state_monitor import CORRUPT_AFTER as FIRST
    from scripts.state_monitor import fit_monitor, monitor_scores
    from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel, _observe_core

    repo = DreamerRepo(args.repo, task=args.task)
    wm = DreamerWorldModel(repo, args.checkpoint)._load()
    dyn = wm.dynamics
    device = torch.device(repo.config.device)
    cal, test = windows(args.episodes, args.stride, args.min_return)
    half = len(cal["ctx"]) // 2
    fit = {k: v[:half] for k, v in cal.items()}  # windows come in episode order, so the halves share no episode apart from the boundary one
    conf = {k: v[half:] for k, v in cal.items()}

    def tens(a: np.ndarray, scale: float = 1.0) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=device) / scale

    @torch.no_grad()
    def rollout(data: dict[str, np.ndarray], seed: int, corrupt: Any) -> tuple[torch.Tensor, torch.Tensor]:
        ctx, prev, fut, real = tens(data["ctx"], 255.0), tens(data["prev"]), tens(data["fut"]), tens(data["real"], 255.0)
        errs, states = [], []
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            stoch, deter = _observe_core(wm, ctx, prev)
            state = {"stoch": stoch, "deter": deter}
            for t in range(fut.shape[1]):
                state = dyn.img_step(state, fut[:, t])
                pred = wm.heads["decoder"](dyn.get_feat(state)[:, None])["image"].mode()[:, 0].float().clamp(0, 1)
                errs.append(((pred - real[:, t]) ** 2).mean(dim=(1, 2, 3)))
                if corrupt is not None and t == FIRST:
                    state = corrupt(state)
                states.append(state["deter"].clone())
        return torch.stack(errs, 1), torch.stack(states, 1)

    def deter_noise(scale: float, spread: torch.Tensor, gen: torch.Generator) -> Any:
        return lambda s: {"stoch": s["stoch"], "deter": s["deter"] + scale * spread * torch.randn(s["deter"].shape, device=device, generator=gen)}

    def wrong_memory(s: Any) -> Any:
        return {"stoch": s["stoch"].roll(1, dims=0), "deter": s["deter"].roll(1, dims=0)}

    results = []
    for seed in range(args.seeds):
        err_fit, st_fit = rollout(fit, seed, None)
        mean, inv = fit_monitor(st_fit)
        ref_state, ref_err = monitor_scores(st_fit, mean, inv).mean(dim=0), err_fit.mean(dim=0)

        def pack(data: dict[str, np.ndarray], corrupt: Any, mean: torch.Tensor = mean, inv: torch.Tensor = inv, ref_state: torch.Tensor = ref_state, ref_err: torch.Tensor = ref_err, seed: int = seed) -> dict:
            err, st = rollout(data, seed, corrupt)
            return {"state": ratios(monitor_scores(st, mean, inv), ref_state, FIRST), "error": ratios(err, ref_err, FIRST)}

        gen = torch.Generator(device=device).manual_seed(seed)
        spread = st_fit[:, FIRST].std(dim=0)
        cases: dict[str, Any] = {f"deter_noise_{s:g}x": deter_noise(s, spread, gen) for s in (0.5, 1.0, 2.0, 4.0)}
        cases["wrong_memory"] = wrong_memory
        res = study(pack(fit, None), pack(conf, None), pack(test, None), {k: pack(test, fn) for k, fn in cases.items()}, FIRST)
        results.append({"model": "dreamer walker100k", "seed": seed, "test_windows": len(test["ctx"]), **res})
        print(results[-1], file=sys.stderr, flush=True)
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("toy", "dreamer"):
        p = sub.add_parser(name)
        p.add_argument("--episodes", required=True, type=Path, nargs="+")
        p.add_argument("--seeds", type=int, default=3)
        p.add_argument("--json", type=Path, required=True)
        if name == "toy":
            p.add_argument("--steps", type=int, default=2000)
        else:
            p.add_argument("--checkpoint", required=True, type=Path)
            p.add_argument("--repo", type=Path, default=Path("/home/poops/dreamerv3-torch"))
            p.add_argument("--task", default="dmc_walker_walk")
            p.add_argument("--stride", type=int, default=25)
            p.add_argument("--min-return", type=float, default=200.0)
    args = ap.parse_args()
    toy(args) if args.command == "toy" else dreamer(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
