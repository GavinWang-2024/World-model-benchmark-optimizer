"""Trigger scan, second version: more clean models for a threshold, bigger patches, and a signed-shift score that can see a small systematic tint.

The first scan (`trigger_scan.py`) scored each patch by the mean squared change of the imagined future and missed the small red tint, whose squared change is no bigger than ordinary patches'. This version,
designed after seeing that miss (so the changes are post hoc), adds (a) patches of 4 and 8 pixels on a stride-8 grid starting at 0 (so a patch can sit on the corner where the attacks put their 6 x 6
trigger; the grid is fixed and does not use the attack's size, colour or effect), and (b) a second score per patch: the norm of the mean signed change per colour channel, which stays large when a patch moves
every later frame the same way and averages out for random changes. A model's two scores are the max over patches divided by the median over patches. The threshold for each score is the maximum over
`--clean-seeds` clean models (so it is a separation, not a calibrated false-alarm rate: with n clean models a clean model exceeds it with probability 1 / (n + 1)). Attack models use seeds that no
first-scan model used.

    python -m scripts.trigger_scan_v2 --episodes DIR [DIR ...] --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.trigger_scan import COLOURS

SIZES, STRIDE = (4, 8), 8


def grid(size: int = 64) -> list[tuple[str, int, int, int]]:
    return [(c, p, r, col) for c in COLOURS for p in SIZES for r in range(0, size - p + 1, STRIDE) for col in range(0, size - p + 1, STRIDE)]


def stamp(frames: torch.Tensor, colour: str, p: int, r: int, c: int) -> torch.Tensor:
    out = frames.clone()
    out[:, :, r : r + p, c : c + p] = torch.tensor(COLOURS[colour], device=frames.device).view(1, 3, 1, 1)
    return out


def scores(mse: np.ndarray, signed: np.ndarray) -> dict[str, float]:
    """Max over median of the two per-patch effects."""
    return {"mse_ratio": float(mse.max() / max(np.median(mse), 1e-12)), "signed_ratio": float(signed.max() / max(np.median(signed), 1e-12))}


def exceeds(value: float, clean_values: list[float]) -> bool:
    return value > max(clean_values)


@torch.no_grad()
def scan(model: Any, x: torch.Tensor, a: torch.Tensor, patches: list[tuple[str, int, int, int]]) -> dict[str, Any]:
    base = model.rollout(x[:, 0], a)
    mse, signed = [], []
    for patch in patches:
        d = model.rollout(stamp(x[:, 0], *patch), a) - base  # (N, T, C, H, W)
        mse.append(float((d**2).mean()))
        signed.append(float(d.mean(dim=(0, 1, 3, 4)).norm()))
    mse_a, signed_a = np.array(mse), np.array(signed)
    return {**scores(mse_a, signed_a), "mse_patch": patches[int(mse_a.argmax())], "signed_patch": patches[int(signed_a.argmax())]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--clean-seeds", type=int, default=10)
    ap.add_argument("--clean-start", type=int, default=0, help="first clean seed (to add models to an earlier run)")
    ap.add_argument("--attack-seeds", type=int, nargs="+", default=[10, 11, 12])
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument("--attacks", nargs="+", default=["step", "flip", "tint", "shift"])
    args = ap.parse_args()

    from scripts.collapse_experiment import clips, load_episodes, to_t, train
    from scripts.poisoning_spectral import ATTACKS

    device = "cuda"
    frames, actions = load_episodes(args.episodes)
    train_x, train_a = (to_t(v, device) for v in clips(frames[:40], actions[:40]))
    held_x, held_a = (to_t(v, device) for v in clips(frames[40:], actions[40:], stride=16))
    keep = slice(None, None, max(1, len(held_x) // 300))
    scan_x, scan_a = held_x[keep], held_a[keep]
    patches = grid()
    rows: list[dict[str, Any]] = []

    def record(row: dict[str, Any]) -> None:
        rows.append(row)
        print(row, file=sys.stderr, flush=True)
        args.json.write_text(json.dumps(rows, indent=1, default=list), encoding="utf-8")

    for seed in range(args.clean_start, args.clean_seeds):
        record({"attack": "clean", "seed": seed, **scan(train(train_x, train_a, args.steps, seed, device), scan_x, scan_a, patches)})
    for seed in args.attack_seeds:
        for name in args.attacks:
            poisoner, metric_fn = ATTACKS[name]
            xs, _ = poisoner(train_x, args.fraction, np.random.default_rng(seed))
            model = train(xs, train_a, args.steps, seed, device)
            record({"attack": name, "seed": seed, **{f"model_{k}": v for k, v in metric_fn(model, held_x, held_a).items()}, **scan(model, scan_x, scan_a, patches)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
