"""A calibrated validity horizon for imagined rollouts (an adaptation of HALT-style truncation, arXiv slides at NeurIPS 2026, with conformal risk control), on the trained Dreamer walker model.

Question: how many steps of an imagined rollout can be trusted, using only a signal available without the real future? The signal is the sampling disagreement: the variance, across K imagination seeds, of the
decoded frames at each step. The rule truncates the rollout before the first step whose disagreement exceeds a threshold lambda. A rollout violates if the error of any kept step exceeds a tolerance tau
(mean squared image error of the seed-mean prediction against the real frame). Lambda is chosen on calibration windows as the largest value whose conformal risk, (violations + 1) / (n + 1), is at most alpha,
so the longest trusted horizon at that risk; it is then evaluated on test windows from other episodes (calibration: even-numbered episodes, test: odd-numbered). Baseline: the single fixed horizon, chosen the
same way on the same calibration windows, that does not use the signal. The signal is useful only if its horizon is longer than the fixed one at the same test violation rate. tau and alpha are set beforehand.

    python scripts/validity_horizon.py --checkpoint ../dreamerv3-torch/logdir/walker100k --episodes DIR [DIR ...] --json out.json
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

CONTEXT = 5


def make_windows(dirs: list[Path], stride: int, horizon: int, min_return: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    paths = sorted(p for d in dirs for p in d.glob("*.npz"))
    sides: tuple[dict[str, list], dict[str, list]] = ({k: [] for k in ("ctx", "prev", "fut", "real")}, {k: [] for k in ("ctx", "prev", "fut", "real")})
    kept = 0
    for p in paths:
        with np.load(p) as ep:
            if float(np.sum(ep["reward"])) < min_return:
                continue
            img, act = ep["image"], ep["action"].astype(np.float32)
        side = sides[kept % 2]
        kept += 1
        for s in range(0, len(img) - CONTEXT - horizon, stride):
            prev = np.zeros((CONTEXT, act.shape[1]), np.float32)
            prev[1:] = act[s + 1 : s + CONTEXT]
            side["ctx"].append(img[s : s + CONTEXT])
            side["prev"].append(prev)
            side["fut"].append(act[s + CONTEXT : s + CONTEXT + horizon])
            side["real"].append(img[s + CONTEXT : s + CONTEXT + horizon])
    return tuple({k: np.stack(v) for k, v in side.items()} for side in sides)  # type: ignore[return-value]


def kept_steps(uncertainty: np.ndarray, lam: float) -> np.ndarray:
    """Number of steps kept per window: those before the first step whose uncertainty exceeds lam (N, T) -> (N,)."""
    over = uncertainty > lam
    kept: np.ndarray = np.where(over.any(axis=1), over.argmax(axis=1), uncertainty.shape[1])
    return kept


def violations(error: np.ndarray, kept: np.ndarray, tau: float) -> np.ndarray:
    """1 where any kept step's error exceeds tau."""
    mask = np.arange(error.shape[1])[None, :] < kept[:, None]
    hit: np.ndarray = np.asarray(((error > tau) & mask).any(axis=1))
    return hit


def calibrate(uncertainty: np.ndarray, error: np.ndarray, tau: float, alpha: float) -> float:
    """The largest lambda (longest horizon) whose conformal risk (violations + 1) / (n + 1) is at most alpha; -inf if none (keep nothing)."""
    n = len(error)
    best = -np.inf
    for lam in np.unique(uncertainty):  # risk is non-decreasing in lambda
        v = violations(error, kept_steps(uncertainty, lam), tau)
        if (v.sum() + 1) / (n + 1) <= alpha:
            best = float(lam)
        else:
            break
    return best


def calibrate_fixed(error: np.ndarray, tau: float, alpha: float) -> int:
    """The longest fixed horizon h whose conformal risk is at most alpha."""
    n, best = len(error), 0
    for h in range(1, error.shape[1] + 1):
        v = violations(error, np.full(n, h), tau)
        if (v.sum() + 1) / (n + 1) <= alpha:
            best = h
        else:
            break
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--repo", type=Path, default=Path("/home/poops/dreamerv3-torch"))
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--min-return", type=float, default=200.0)
    ap.add_argument("--seeds", type=int, default=5, help="imagination seeds for the disagreement signal")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.02, 0.03])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    import torch

    from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel, _observe_core

    repo = DreamerRepo(args.repo, task=args.task)
    wm = DreamerWorldModel(repo, args.checkpoint)._load()
    dyn = wm.dynamics
    device = torch.device(repo.config.device)
    cal, test = make_windows(args.episodes, args.stride, args.horizon, args.min_return)
    print(f"calibration windows {len(cal['ctx'])}, test windows {len(test['ctx'])}", file=sys.stderr, flush=True)

    @torch.no_grad()
    def imagine(data: dict[str, np.ndarray], seed: int) -> Any:
        ctx, prev, fut = (torch.tensor(data[k], dtype=torch.float32, device=device) for k in ("ctx", "prev", "fut"))
        outs = []
        for i in range(0, len(ctx), 64):
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(seed)
                stoch, deter = _observe_core(wm, ctx[i : i + 64] / 255.0, prev[i : i + 64])
                state = {"stoch": stoch, "deter": deter}
                frames = []
                for t in range(fut.shape[1]):
                    state = dyn.img_step(state, fut[i : i + 64, t])
                    frames.append(wm.heads["decoder"](dyn.get_feat(state)[:, None])["image"].mode()[:, 0].float().clamp(0, 1))
                outs.append(torch.stack(frames, 1))
        return torch.cat(outs)

    def signals(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        runs = torch.stack([imagine(data, s) for s in range(args.seeds)])  # (K, N, T, H, W, C)
        uncertainty = runs.var(dim=0).mean(dim=(2, 3, 4)).cpu().numpy()
        truth = torch.tensor(data["real"], dtype=torch.float32, device=device) / 255.0
        error = ((runs[0] - truth) ** 2).mean(dim=(2, 3, 4)).cpu().numpy()
        return uncertainty, error

    u_cal, e_cal = signals(cal)
    u_test, e_test = signals(test)
    results = []
    for tau in args.taus:
        for alpha in args.alphas:
            lam = calibrate(u_cal, e_cal, tau, alpha)
            h_fixed = calibrate_fixed(e_cal, tau, alpha)
            kept = kept_steps(u_test, lam) if np.isfinite(lam) else np.zeros(len(e_test), dtype=int)
            row = {"tau": tau, "alpha": alpha, "calibration_windows": len(e_cal), "test_windows": len(e_test), "lambda": lam if np.isfinite(lam) else None,
                   "signal_mean_trusted_steps": float(kept.mean()), "signal_test_violation_rate": float(violations(e_test, kept, tau).mean()),
                   "fixed_horizon_steps": h_fixed, "fixed_test_violation_rate": float(violations(e_test, np.full(len(e_test), h_fixed), tau).mean()),
                   "unlimited_test_violation_rate": float(violations(e_test, np.full(len(e_test), e_test.shape[1]), tau).mean()),
                   "rank_correlation_uncertainty_error": float(np.mean([_spearman(u_test[i], e_test[i]) for i in range(len(e_test))]))}
            results.append(row)
            print(row, file=sys.stderr, flush=True)
    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    raise SystemExit(main())
