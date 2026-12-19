"""A state-level monitor for corrupted world-model memory, compared with the per-step error shield of `state_corruption_experiment.py` / `state_corruption_dreamer.py`.

The error shield needs the real frame at every step. This monitor looks only at the model's own latent state: the distance of the state at each step from the states the model has on clean calibration
windows at that step (Mahalanobis distance with a shrunk covariance: 0.5 * sample covariance + 0.5 * mean variance * identity; fixed beforehand, not tuned). It needs no real frame, so it also works for open-loop
imagination. Both detectors are scored on the same corrupted rollouts by AUROC (corrupted windows against clean windows; 0.5 is chance, 1.0 is perfect) and by alarm rate at the 99th-percentile threshold of
the calibration windows.

    python -m scripts.state_monitor toy --episodes DIR [DIR ...] --json out.json
    python scripts/state_monitor.py dreamer --checkpoint ../dreamerv3-torch/logdir/walker100k --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CORRUPT_AFTER = 3  # Dreamer; the toy script uses 2 (see state_corruption_experiment.CORRUPT_AFTER)


def fit_monitor(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-step mean (T, D) and inverse of the shrunk covariance (T, D, D) of calibration states (N, T, D)."""
    mean = states.mean(dim=0)
    inv = []
    for t in range(states.shape[1]):
        centred = states[:, t] - mean[t]
        cov = centred.T @ centred / max(len(states) - 1, 1)
        shrunk = 0.5 * cov + 0.5 * torch.diagonal(cov).mean() * torch.eye(cov.shape[0], device=cov.device)
        inv.append(torch.linalg.inv(shrunk.double()).float())
    return mean, torch.stack(inv)


def monitor_scores(states: torch.Tensor, mean: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Squared Mahalanobis distance of each state (N, T, D) from the calibration distribution at its step: (N, T)."""
    d = states - mean
    return torch.einsum("ntd,tde,nte->nt", d, inv, d)


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    scores = np.concatenate([positive, negative])
    ranks = scores.argsort().argsort().astype(float) + 1.0
    # average ranks over ties
    for value in np.unique(scores):
        tied = scores == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    n_pos, n_neg = len(positive), len(negative)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def window_score(per_step: torch.Tensor, thresholds: torch.Tensor, first: int) -> np.ndarray:
    """Per window: the largest per-step score, relative to that step's threshold, over steps `first` onward."""
    return (per_step[:, first:] / thresholds[first:]).max(dim=1).values.cpu().numpy()


def compare(clean_err: torch.Tensor, bad_err: torch.Tensor, clean_mon: torch.Tensor, bad_mon: torch.Tensor, err_thr: torch.Tensor, mon_thr: torch.Tensor, first: int) -> dict:
    out = {}
    for name, c, b, thr in (("error shield", clean_err, bad_err, err_thr), ("state monitor", clean_mon, bad_mon, mon_thr)):
        sc, sb = window_score(c, thr, first), window_score(b, thr, first)
        out[name] = {"auroc": auroc(sb, sc), "alarm_rate_corrupted": float((sb > 1).mean()), "alarm_rate_clean": float((sc > 1).mean())}
    return out


def toy(args: argparse.Namespace) -> list[dict]:
    from scripts.collapse_experiment import clips, load_episodes, to_t, train
    from scripts.state_corruption_experiment import CORRUPT_AFTER as FIRST_AFFECTED
    from scripts.state_corruption_experiment import (
        STATE_NOISE_SIZES,
        noise_corruption,
        per_step_mse,
        swap_corruption,
    )

    device = "cuda"
    frames, actions = load_episodes(args.episodes)
    train_x, train_a = (to_t(a, device) for a in clips(frames[:40], actions[:40]))
    cal_x, cal_a = (to_t(a, device) for a in clips(frames[40:44], actions[40:44], stride=8))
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
        return torch.stack(preds, 1), torch.stack(states, 1)

    results = []
    for seed in range(args.seeds):
        model = train(train_x, train_a, args.steps, seed, device)
        pc, sc = rollout(model, cal_x, cal_a, None)
        err_cal = per_step_mse(pc, cal_x[:, 1:])
        mean, inv = fit_monitor(sc)
        mon_cal = monitor_scores(sc, mean, inv)
        err_thr, mon_thr = torch.quantile(err_cal, 0.99, dim=0), torch.quantile(mon_cal, 0.99, dim=0)
        pt, st = rollout(model, test_x, test_a, None)
        clean_err, clean_mon = per_step_mse(pt, test_x[:, 1:]), monitor_scores(st, mean, inv)
        spread = model.enc(test_x[:, 0]).std(dim=0)
        gen = torch.Generator(device=device).manual_seed(seed)
        cases: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {f"noise_{s:g}x": noise_corruption(s, spread, gen) for s in STATE_NOISE_SIZES}
        cases["wrong_memory"] = swap_corruption
        for name, fn in cases.items():
            pb, sb = rollout(model, test_x, test_a, fn)
            row = {"model": "toy", "seed": seed, "corruption": name, "windows": len(test_x),
                   **compare(clean_err, per_step_mse(pb, test_x[:, 1:]), clean_mon, monitor_scores(sb, mean, inv), err_thr, mon_thr, FIRST_AFFECTED)}
            results.append(row)
            print(row, file=sys.stderr, flush=True)
            args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def dreamer(args: argparse.Namespace) -> list[dict]:
    from scripts.state_corruption_dreamer import windows
    from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel, _observe_core

    repo = DreamerRepo(args.repo, task=args.task)
    wm = DreamerWorldModel(repo, args.checkpoint)._load()
    dyn = wm.dynamics
    device = torch.device(repo.config.device)
    cal, test = windows(args.episodes, args.stride, args.min_return)
    first = CORRUPT_AFTER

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
                if corrupt is not None and t == first:
                    state = corrupt(state)
                states.append(state["deter"].clone())  # the recurrent state: what carries the memory
        return torch.stack(errs, 1), torch.stack(states, 1)

    def deter_noise(scale: float, spread: torch.Tensor, gen: torch.Generator) -> Any:
        return lambda s: {"stoch": s["stoch"], "deter": s["deter"] + scale * spread * torch.randn(s["deter"].shape, device=device, generator=gen)}

    def wrong_memory(s: Any) -> Any:
        return {"stoch": s["stoch"].roll(1, dims=0), "deter": s["deter"].roll(1, dims=0)}

    results = []
    for seed in range(args.seeds):
        err_cal, st_cal = rollout(cal, seed, None)
        mean, inv = fit_monitor(st_cal)
        err_thr, mon_thr = torch.quantile(err_cal, 0.99, dim=0), torch.quantile(monitor_scores(st_cal, mean, inv), 0.99, dim=0)
        clean_err, st_clean = rollout(test, seed, None)
        clean_mon = monitor_scores(st_clean, mean, inv)
        spread = st_cal[:, first].std(dim=0)
        gen = torch.Generator(device=device).manual_seed(seed)
        cases: dict[str, Any] = {f"deter_noise_{s:g}x": deter_noise(s, spread, gen) for s in (0.5, 1.0, 2.0, 4.0)}
        cases["wrong_memory"] = wrong_memory
        for name, fn in cases.items():
            err_b, st_b = rollout(test, seed, fn)
            row = {"model": "dreamer walker100k", "seed": seed, "corruption": name, "windows": len(test["ctx"]),
                   **compare(clean_err, err_b, clean_mon, monitor_scores(st_b, mean, inv), err_thr, mon_thr, first)}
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
        p.add_argument("--seeds", type=int, default=3)
        p.add_argument("--json", type=Path, required=True)
        if name == "toy":
            p.add_argument("--steps", type=int, default=2000)
        else:
            p.add_argument("--checkpoint", required=True, type=Path)
            p.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
            p.add_argument("--task", default="dmc_walker_walk")
            p.add_argument("--stride", type=int, default=25)
            p.add_argument("--min-return", type=float, default=200.0)
    args = ap.parse_args()
    toy(args) if args.command == "toy" else dreamer(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
