"""Does the world model's own surprise flag corrupted input, and how does it compare with the embedding detector?

    python scripts/surprise_novelty_check.py --checkpoint <logdir> [--repo <dreamerv3-torch>] --json out.json

Surprise is the KL divergence from what the model predicted for a frame (its prior, from the previous state and the real action) to what it believes after seeing it (the posterior), which is the signal
it was trained to keep small. A detector needs no second model: the threshold is a quantile of the surprise on clean clips the model was not fitted to.

The comparison is on the same clips and the same corruptions as the encoder-embedding detector in `safety_demo_dreamer.py` (part C2), at several strengths so the point where each goes blind is visible.
Clips are simulator scenarios: the context and the continuation, with the real actions that produced them. Clean clips 0-7 set the threshold (the `--quantile` of per-frame surprise), clean clips 8-13
measure the false-flag rate, and the same clips 8-13 are then corrupted. Negative results are reported the same way as positive ones.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np

from worldoptbench.models.dreamer import DreamerRepo, DreamerSimScenarios, DreamerWorldModel
from worldoptbench.safety.robustness import brightness, gaussian_noise, occlusion
from worldoptbench.safety.uncertainty import LatentNovelty

ROOT = Path(__file__).resolve().parents[1]
CORRUPTIONS = (
    ("gaussian_noise", gaussian_noise, (0.05, 0.1, 0.3)),
    ("occlusion", occlusion, (0.1, 0.25, 0.5)),
    ("brightness", brightness, (0.1, 0.2, 0.5)),
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--quantile", type=float, default=0.99)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    repo = DreamerRepo(args.repo, task=args.task)
    model = DreamerWorldModel(repo, args.checkpoint)
    scenarios = DreamerSimScenarios(repo)
    scenario = functools.lru_cache(maxsize=None)(lambda seed: scenarios({"seed": seed}, args.horizon))

    def clip(seed: int):
        kw = scenario(seed).generate_kwargs
        return list(kw["init_video"]) + list(scenario(seed).reference_frames), list(kw["context_actions"]) + list(kw["actions"])

    def surprise(seed: int, fn=None, strength: float = 0.0) -> np.ndarray:
        frames, actions = clip(seed)
        if fn is not None:
            frames = fn(frames, np.random.default_rng(seed), strength)
        return model.frame_surprise(frames, actions)

    def embedding_flags(seed: int, detector: LatentNovelty, fn=None, strength: float = 0.0) -> float:
        frames, _ = clip(seed)
        if fn is not None:
            frames = fn(frames, np.random.default_rng(seed), strength)
        return float(detector.flag(model.frame_embeddings(frames)).mean())

    fit, calibrate, held = range(8), range(8, 11), range(8, 14)
    print("surprise on clean clips", file=sys.stderr)
    clean = np.concatenate([surprise(s) for s in fit])
    threshold = float(np.quantile(clean, args.quantile))
    held_clean = np.concatenate([surprise(s) for s in held])
    # the embedding detector, fitted and calibrated as in part C2 so the two are compared on equal footing
    embed_train = np.concatenate([model.frame_embeddings(clip(s)[0]) for s in fit])
    embed_cal = np.concatenate([model.frame_embeddings(clip(s)[0]) for s in calibrate])
    detector = LatentNovelty(shrinkage=0.2).fit(embed_train, calibration=embed_cal)

    out: dict = {"checkpoint": str(args.checkpoint), "quantile": args.quantile, "threshold": threshold,
                 "clean_surprise": {"median": float(np.median(clean)), "p99": threshold, "max": float(clean.max())},
                 "false_flag_rate": {"surprise": float((held_clean > threshold).mean()),
                                     "embedding": float(np.mean([embedding_flags(s, detector) for s in held]))},
                 "corruptions": {}}
    print(f"threshold {threshold:.3f}; false flags: surprise {out['false_flag_rate']['surprise']:.1%}, embedding {out['false_flag_rate']['embedding']:.1%}", file=sys.stderr)
    for name, fn, strengths in CORRUPTIONS:
        for strength in strengths:
            s = np.concatenate([surprise(seed, fn, strength) for seed in held])
            row = {"surprise_flag_rate": float((s > threshold).mean()), "surprise_median": float(np.median(s)),
                   "embedding_flag_rate": float(np.mean([embedding_flags(seed, detector, fn, strength) for seed in held]))}
            out["corruptions"][f"{name}_{strength:g}"] = row
            print(f"  {name:15s} {strength:<5g} surprise flags {row['surprise_flag_rate']:6.1%} (median {row['surprise_median']:.3f})   embedding flags {row['embedding_flag_rate']:6.1%}", file=sys.stderr)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("wrote", args.json, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
