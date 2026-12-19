"""State corruption and a re-anchoring shield on the trained DreamerV3 walker model (the real-model counterpart of `state_corruption_experiment.py`; no retraining).

Each window: 5 real context frames update the latent state, then the model imagines 20 steps (1 s) under the recorded actions. After imagined step 3 the latent state is corrupted:

* deter_noise_Nx: Gaussian noise on the deterministic (recurrent) state, N times its per-dimension spread over calibration windows at that step;
* stoch_resample: the stochastic (discrete) part is replaced by a uniformly random class in every slot;
* wrong_memory: the whole state is replaced by the state of a different window.

The shield sees the real frame at every step, alarms when the prediction's mean squared error beats the 99th percentile of that step's error on clean calibration windows (even-numbered episodes; the
reported numbers use odd-numbered episodes), and recovers by a posterior update with the real frame (encoder + posterior, as in the context phase). Nothing is tuned on the reported windows.

    python scripts/state_corruption_dreamer.py --checkpoint ../dreamerv3-torch/logdir/walker100k --episodes DIR [DIR ...] --json out.json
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

CONTEXT, HORIZON, CORRUPT_AFTER = 5, 20, 3
NOISE_SIZES = [0.5, 1.0, 2.0, 4.0]


def windows(dirs: list[Path], stride: int, min_return: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Context/future windows from recorded episodes; calibration = even-numbered episodes, test = odd-numbered (by sorted order across the directories)."""
    paths = sorted(p for d in dirs for p in d.glob("*.npz"))
    out: tuple[dict[str, list], dict[str, list]] = ({k: [] for k in ("ctx", "prev", "fut", "real")}, {k: [] for k in ("ctx", "prev", "fut", "real")})
    kept = 0
    for p in paths:
        with np.load(p) as ep:
            if float(np.sum(ep["reward"])) < min_return:
                continue
            img, act = ep["image"], ep["action"].astype(np.float32)
        side = out[kept % 2]
        kept += 1
        for s in range(0, len(img) - CONTEXT - HORIZON, stride):
            prev = np.zeros((CONTEXT, act.shape[1]), np.float32)
            prev[1:] = act[s + 1 : s + CONTEXT]
            side["ctx"].append(img[s : s + CONTEXT])
            side["prev"].append(prev)
            side["fut"].append(act[s + CONTEXT : s + CONTEXT + HORIZON])
            side["real"].append(img[s + CONTEXT : s + CONTEXT + HORIZON])
    return tuple({k: np.stack(v) for k, v in side.items()} for side in out)  # type: ignore[return-value]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--min-return", type=float, default=200.0)
    ap.add_argument("--seeds", type=int, default=3, help="sampling seeds for the imagined rollouts")
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    import torch

    from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel, _observe_core

    repo = DreamerRepo(args.repo, task=args.task)
    model = DreamerWorldModel(repo, args.checkpoint)
    wm = model._load()
    dyn = wm.dynamics
    device = torch.device(repo.config.device)
    cal, test = windows(args.episodes, args.stride, args.min_return)
    print(f"calibration windows {len(cal['ctx'])}, test windows {len(test['ctx'])}", file=sys.stderr)

    def tens(a: np.ndarray, scale: float = 1.0) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=device) / scale

    @torch.no_grad()
    def run(data: dict[str, np.ndarray], seed: int, corrupt: Any, thresholds: torch.Tensor | None, spread: dict | None = None) -> Any:
        """Returns (per-step MSE (B, N), alarms (B, N), the deterministic states per step (list) for the spread estimate)."""
        ctx, prev, fut, real = tens(data["ctx"], 255.0), tens(data["prev"]), tens(data["fut"]), tens(data["real"], 255.0)
        errs, alarms, deters = [], [], []
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            stoch, deter = _observe_core(wm, ctx, prev)
            state = {"stoch": stoch, "deter": deter}
            for t in range(fut.shape[1]):
                state = dyn.img_step(state, fut[:, t])
                feat = dyn.get_feat(state)
                pred = wm.heads["decoder"](feat[:, None])["image"].mode()[:, 0].float().clamp(0, 1)
                err = ((pred - real[:, t]) ** 2).mean(dim=(1, 2, 3))
                alarm = torch.zeros(len(err), dtype=torch.bool, device=device)
                if thresholds is not None:
                    alarm = err > thresholds[t]
                    if alarm.any():
                        embed = wm.encoder({"image": real[:, t][:, None]})[:, 0]
                        x = dyn._obs_out_layers(torch.cat([state["deter"], embed], -1))
                        stats = dyn._suff_stats_layer("obs", x)
                        post = {"stoch": dyn.get_dist(stats).sample(), "deter": state["deter"]}
                        m = alarm[:, None]
                        state = {"stoch": torch.where(m[:, :, None], post["stoch"], state["stoch"]), "deter": torch.where(m, post["deter"], state["deter"])}
                deters.append(state["deter"].clone())
                if corrupt is not None and t == CORRUPT_AFTER:
                    state = corrupt(state, spread[t] if spread else None)
                errs.append(err)
                alarms.append(alarm)
        return torch.stack(errs, 1), torch.stack(alarms, 1), deters

    def deter_noise(scale: float, gen: torch.Generator) -> Any:
        return lambda s, sp: {"stoch": s["stoch"], "deter": s["deter"] + scale * sp * torch.randn(s["deter"].shape, device=device, generator=gen)}

    def stoch_resample(gen: torch.Generator) -> Any:
        def f(s: Any, _sp: Any) -> Any:
            b, n, c = s["stoch"].shape
            idx = torch.randint(0, c, (b, n), device=device, generator=gen)
            return {"stoch": torch.nn.functional.one_hot(idx, c).float(), "deter": s["deter"]}
        return f

    def wrong_memory(s: Any, _sp: Any) -> Any:
        return {"stoch": s["stoch"].roll(1, dims=0), "deter": s["deter"].roll(1, dims=0)}

    after = slice(CORRUPT_AFTER + 1, None)
    results = []
    for seed in range(args.seeds):
        cal_err, _, cal_deters = run(cal, seed, None, None)
        thresholds = torch.quantile(cal_err, 0.99, dim=0)
        spread = {t: d.std(dim=0) for t, d in enumerate(cal_deters)}
        clean_err, _, _ = run(test, seed, None, None)
        _, clean_alarms, _ = run(test, seed, None, thresholds)
        shield_clean_err, _, _ = run(test, seed, None, thresholds)
        gen = torch.Generator(device=device).manual_seed(seed)
        cases = {f"deter_noise_{s:g}x": deter_noise(s, gen) for s in NOISE_SIZES}
        cases["stoch_resample"] = stoch_resample(gen)
        cases["wrong_memory"] = wrong_memory
        for name, fn in cases.items():
            err, _, _ = run(test, seed, fn, None, spread)
            err_s, alarms, _ = run(test, seed, fn, thresholds, spread)
            row = {"seed": seed, "corruption": name, "windows": len(test["ctx"]), "clean_error_after": float(clean_err[:, after].mean()), "corrupted_error_after": float(err[:, after].mean()),
                   "corrupted_error_first_affected_step": float(err[:, CORRUPT_AFTER + 1].mean()), "corrupted_error_last_step": float(err[:, -1].mean()),
                   "shield_alarm_rate": float(alarms[:, after].any(dim=1).float().mean()), "shield_false_alarm_rate_clean": float(clean_alarms.any(dim=1).float().mean()),
                   "shielded_error_after": float(err_s[:, after].mean()), "shielded_clean_error_after": float(shield_clean_err[:, after].mean())}
            results.append(row)
            print(row, file=sys.stderr, flush=True)
            args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
