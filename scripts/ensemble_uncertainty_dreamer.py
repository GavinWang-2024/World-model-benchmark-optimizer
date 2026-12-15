"""Does disagreement between two independently trained world models predict forecast error better than one model's disagreement with itself?

    python scripts/ensemble_uncertainty_dreamer.py --checkpoint ../dreamerv3-torch/logdir/walker_s0 --second ../dreamerv3-torch/logdir/walker_s1 \\
        --repo ../dreamerv3-torch --json out.json

For each scenario the first model forecasts a rollout and its per-step error against the simulator's true frames is computed. Two uncertainty curves
are compared against that error with a rank correlation over the rollout:

  sampling  the first model with several latent-sampling seeds (a stochastic model disagreeing with itself)
  ensemble  the two checkpoints on the same request, averaged over the same seeds (two models trained from different seeds disagreeing)

The question is whether between-model disagreement is a better early warning than within-model noise. Two checkpoints is the smallest ensemble that
can answer it, and the answer is for these two models on this simulator. The error is the first model's, so the ensemble signal uses information the
error does not (the second model).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def per_step_error(frames, reference) -> np.ndarray:
    return np.array([np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))) / 255.0 for a, b in zip(frames, reference)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--second", required=True, type=Path, help="a second, independently trained checkpoint")
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--scenarios", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    from worldoptbench.models.dreamer import DreamerRepo, DreamerSimScenarios, DreamerWorldModel
    from worldoptbench.safety.uncertainty import (
        ensemble_disagreement,
        informativeness,
        sampling_disagreement,
    )

    repo = DreamerRepo(args.repo, task=args.task)
    first, second = DreamerWorldModel(repo, args.checkpoint), DreamerWorldModel(repo, args.second)
    scenarios = DreamerSimScenarios(repo)
    seeds = [100 + i for i in range(args.seeds)]

    def gen(model):
        return lambda seed, **req: model.generate(seed=seed, horizon=args.horizon, **req).frames

    rows = []
    for s in range(args.scenarios):
        sc = scenarios({"seed": s}, args.horizon)
        request = dict(sc.generate_kwargs)
        request.pop("seed", None)
        error = per_step_error(gen(first)(100, **request), sc.reference_frames)
        within = sampling_disagreement(gen(first), seeds, **request)
        between = ensemble_disagreement([gen(first), gen(second)], seeds, **request)
        a, b = informativeness(within, error), informativeness(between, error)
        rows.append({"scenario": s, "sampling_spearman": a.spearman, "ensemble_spearman": b.spearman,
                     "mean_error": float(error.mean()), "mean_sampling": float(within.mean()), "mean_ensemble": float(between.mean())})
        print(f"scenario {s}: within-model {a.spearman if a.spearman is None else round(a.spearman, 2)}  between-models {b.spearman if b.spearman is None else round(b.spearman, 2)}")

    def summary(key):
        v = [r[key] for r in rows if r[key] is not None]
        return {"median": statistics.median(v) if v else None, "n_above_0.3": int(sum(x >= 0.3 for x in v)), "of": len(v)}

    out = {"first": str(args.checkpoint), "second": str(args.second), "horizon_seconds": args.horizon, "seeds": len(seeds),
           "sampling": summary("sampling_spearman"), "ensemble": summary("ensemble_spearman"), "scenarios": rows}
    print("within-model :", out["sampling"])
    print("between-model:", out["ensemble"])
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
