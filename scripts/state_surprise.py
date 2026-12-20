"""Wrong-memory detection from the world model's own surprise, on the trained DreamerV3 walker model.

The error shield (`state_corruption_dreamer.py`) alarms on the pixel error of the imagined frame against the real one and catches only 22% to 34% of wrong memories: a swapped state is a plausible walker,
and in pixels most walker poses look alike. Two signals read the same real frames in the model's own latent space instead:

* kl: the KL divergence from the observation-conditioned (posterior) latent to the imagined (prior) latent at the step, the model's surprise at the real frame (the quantity DreamerV3 trains to be small);
* embedding error: the squared distance between the encoder's embedding of the imagined frame and of the real frame.

Per step the three scores (pixel error, kl, embedding error) are divided by their median over the first half of the calibration windows at that step; a window's score is the maximum (or, as a second aggregation, the mean) over the steps after
the corruption (step 3). Thresholds are split-conformal (alpha = 0.05) on the second half of the calibration windows (clean); a combined alarm fires if any of the three exceeds its own alpha / 3 threshold.
Calibration = even-numbered episodes, test = odd-numbered. Corruptions: the wrong memory (state of another window) and noise on the deterministic state at 1x and 2x its spread.

    python scripts/state_surprise.py --checkpoint ../dreamerv3-torch/logdir/walker100k --episodes DIR [DIR ...] --json out.json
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

CORRUPT_AFTER, SIGNALS = 3, ("pixel", "kl", "embedding")


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float("inf") if k > n else float(np.sort(scores)[k - 1])


def window_scores(step_scores: np.ndarray, medians: np.ndarray, agg: str = "max") -> np.ndarray:
    """(N, T) step scores -> per-window maximum (or mean, agg="mean") over the steps after the corruption of score / per-step median."""
    ratios = (step_scores / np.maximum(medians, 1e-12))[:, CORRUPT_AFTER + 1 :]
    return np.asarray(ratios.max(axis=1) if agg == "max" else ratios.mean(axis=1))


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    ranks = np.concatenate([positive, negative]).argsort().argsort().astype(float) + 1.0
    n1, n2 = len(positive), len(negative)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def evaluate(cal: dict[str, np.ndarray], clean: dict[str, np.ndarray], corrupted: dict[str, dict[str, np.ndarray]], alpha: float = 0.05, agg: str = "max", signals: tuple[str, ...] = SIGNALS) -> dict[str, Any]:
    """Each argument maps signal -> (N, T) step scores. Calibration windows are split in half by order: medians from the first, thresholds from the second."""
    n = len(cal[signals[0]]) // 2
    medians = {k: np.median(cal[k][:n], axis=0) for k in signals}
    thresholds = {k: conformal_threshold(window_scores(cal[k][n:], medians[k], agg), alpha / len(signals)) for k in signals}
    solo = {k: conformal_threshold(window_scores(cal[k][n:], medians[k], agg), alpha) for k in signals}

    def rates(data: dict[str, np.ndarray]) -> dict[str, float]:
        ws = {k: window_scores(data[k], medians[k], agg) for k in signals}
        out = {k: float((ws[k] > solo[k]).mean()) for k in signals}
        out["combined"] = float(np.any([ws[k] > thresholds[k] for k in signals], axis=0).mean())
        return out

    clean_ws = {k: window_scores(clean[k], medians[k], agg) for k in signals}
    result: dict[str, Any] = {"calibration_windows_for_threshold": len(cal[signals[0]]) - n, "clean_alarm_rates": rates(clean), "corruptions": {}}
    for name, data in corrupted.items():
        ws = {k: window_scores(data[k], medians[k], agg) for k in signals}
        result["corruptions"][name] = {"alarm_rates": rates(data), "auroc": {k: auroc(ws[k], clean_ws[k]) for k in signals}}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--repo", type=Path, default=Path("/home/poops/dreamerv3-torch"))
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--min-return", type=float, default=200.0)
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
    print(f"calibration windows {len(cal['ctx'])}, test windows {len(test['ctx'])}", file=sys.stderr, flush=True)

    def tens(a: np.ndarray, scale: float = 1.0) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=device) / scale

    @torch.no_grad()
    def run(data: dict[str, np.ndarray], seed: int, corrupt: Any, spread: list[Any] | None) -> tuple[dict[str, np.ndarray], list[Any]]:
        ctx, prev, fut, real = tens(data["ctx"], 255.0), tens(data["prev"]), tens(data["fut"]), tens(data["real"], 255.0)
        scores: dict[str, list[Any]] = {k: [] for k in SIGNALS}
        deters = []
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            stoch, deter = _observe_core(wm, ctx, prev)
            state = {"stoch": stoch, "deter": deter}
            for t in range(fut.shape[1]):
                state = dyn.img_step(state, fut[:, t])
                feat = dyn.get_feat(state)
                pred = wm.heads["decoder"](feat[:, None])["image"].mode()[:, 0].float().clamp(0, 1)
                embed_real = wm.encoder({"image": real[:, t][:, None]})[:, 0]
                embed_pred = wm.encoder({"image": pred[:, None]})[:, 0]
                post_logit = dyn._suff_stats_layer("obs", dyn._obs_out_layers(torch.cat([state["deter"], embed_real], -1)))["logit"]
                p, q = torch.softmax(post_logit, -1), torch.softmax(state["logit"], -1)
                scores["pixel"].append(((pred - real[:, t]) ** 2).mean(dim=(1, 2, 3)))
                scores["kl"].append((p * (torch.log(p + 1e-8) - torch.log(q + 1e-8))).sum(-1).sum(-1))
                scores["embedding"].append(((embed_pred - embed_real) ** 2).mean(-1))
                deters.append(state["deter"].clone())
                if corrupt is not None and t == CORRUPT_AFTER:
                    state = corrupt(state, spread[t] if spread else None)
        return {k: torch.stack(v, 1).cpu().numpy() for k, v in scores.items()}, deters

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
        row = {"seed": seed, "test_windows": len(test["ctx"]), **{agg: evaluate(cal_scores, clean_scores, corrupted, agg=agg) for agg in ("max", "mean")}}
        results.append(row)
        print(json.dumps(row)[:600], file=sys.stderr, flush=True)
    args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
