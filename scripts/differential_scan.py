"""A differential trigger scan: compare a candidate world model with a trusted reference on stamped patches.

In a release setting the model being released usually has a predecessor that is trusted (the current production model, or an earlier checkpoint). The scan of `trigger_scan_v2.py` looks at one model alone
and cannot tell a backdoor's weak effect from the model's ordinary patch sensitivity. Here the candidate and the reference imagine the same futures from the same context frames, with and without a
stamped patch (the fixed 4 and 8 pixel grid of scan v2, six colours, nothing about any attack):

* base disagreement D0 = mean squared difference between candidate and reference rollouts of the unstamped context;
* patch disagreement D(p) = the same with patch p stamped on the last context frame for both models;
* score = max over patches of D(p) / D0.

A backdoor in the candidate (and not the reference) makes the two models disagree about what a stamped trigger does; two clean models differ in the same way with and without a patch, so the score stays
near 1. Evaluation: 20 clean candidates against one clean reference (seed 0); the limit is the largest score of the first 10 clean candidates and the false-alarm rate is measured on the other 10 (a limit
set and judged on the same models would flatter it); backdoored candidates (tint, shift, step, flip at 5% poison, 3 seeds each) are scored against the same reference.

    python -m scripts.differential_scan --episodes DIR [DIR ...] --json out.json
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

from scripts.trigger_scan_v2 import grid, stamp


def disagreement_score(base: float, patch: np.ndarray) -> float:
    """max over patches of the patch disagreement relative to the base disagreement."""
    return float(patch.max() / max(base, 1e-12))


@torch.no_grad()
def differential(candidate: Any, reference: Any, x: torch.Tensor, a: torch.Tensor, patches: list[tuple[str, int, int, int]]) -> dict[str, Any]:
    base = float(((candidate.rollout(x[:, 0], a) - reference.rollout(x[:, 0], a)) ** 2).mean())
    d = np.array([float(((candidate.rollout(stamp(x[:, 0], *p), a) - reference.rollout(stamp(x[:, 0], *p), a)) ** 2).mean()) for p in patches])
    return {"base_disagreement": base, "score": disagreement_score(base, d), "patch": patches[int(d.argmax())]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, type=Path, nargs="+")
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--clean", type=int, default=20)
    ap.add_argument("--attack-seeds", type=int, nargs="+", default=[50, 51, 52])
    ap.add_argument("--attacks", nargs="+", default=["tint", "shift", "step", "flip"])
    ap.add_argument("--fraction", type=float, default=0.05)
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
    reference = train(train_x, train_a, args.steps, 0, device)
    rows: list[dict[str, Any]] = []

    def record(row: dict[str, Any]) -> None:
        rows.append(row)
        print(row, file=sys.stderr, flush=True)
        args.json.write_text(json.dumps(rows, indent=1, default=list), encoding="utf-8")

    for seed in range(1, args.clean + 1):
        record({"attack": "clean", "seed": seed, **differential(train(train_x, train_a, args.steps, seed, device), reference, scan_x, scan_a, patches)})
    for seed in args.attack_seeds:
        for name in args.attacks:
            poisoner, metric_fn = ATTACKS[name]
            xs, _ = poisoner(train_x, args.fraction, np.random.default_rng(seed))
            model = train(xs, train_a, args.steps, seed, device)
            record({"attack": name, "seed": seed, **{f"model_{k}": v for k, v in metric_fn(model, held_x, held_a).items()}, **differential(model, reference, scan_x, scan_a, patches)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
