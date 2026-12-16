"""At what strength does the encoder-embedding novelty detector start flagging corrupted frames?

    python scripts/novelty_strength_sweep.py --checkpoint ../dreamerv3-torch/logdir/walker --repo ../dreamerv3-torch --json out.json

The demo (safety_demo_dreamer.py) tests only strong corruptions. This fits the same detector (Mahalanobis distance on the encoder's embedding
of each frame, threshold from held-out clean frames) and reports the fraction of frames flagged as the corruption grows from imperceptible to
heavy, with the false-flag rate on clean frames for reference. It says where detection begins on this model and simulator; nothing here
transfers to other footage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from worldoptbench.models.dreamer import DreamerRepo, DreamerSimScenarios, DreamerWorldModel
from worldoptbench.safety.robustness import brightness, gaussian_noise, occlusion
from worldoptbench.safety.uncertainty import LatentNovelty

ROOT = Path(__file__).resolve().parents[1]

SWEEPS = {
    "gaussian_noise": (gaussian_noise, [0.005, 0.01, 0.02, 0.05, 0.1, 0.3]),
    "brightness": (brightness, [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]),
    "occlusion": (occlusion, [0.01, 0.02, 0.05, 0.1, 0.25, 0.5]),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    repo = DreamerRepo(args.repo, task="dmc_walker_walk")
    model = DreamerWorldModel(repo, args.checkpoint)
    scenarios = DreamerSimScenarios(repo)
    frames_of = {s: list(scenarios({"seed": s}, args.horizon).reference_frames) for s in range(15)}

    def embed(seed: int, fn=None, strength: float = 0.0):
        frames = frames_of[seed]
        if fn is not None:
            frames = fn(frames, np.random.default_rng(seed), strength)
        return model.frame_embeddings(frames)

    detector = LatentNovelty(shrinkage=0.2).fit(
        np.concatenate([embed(s) for s in range(8)]), calibration=np.concatenate([embed(s) for s in range(8, 11)])
    )
    held_out = range(11, 15)
    out: dict = {
        "feature_dim": int(embed(0).shape[1]),
        "false_flag_rate_clean": float(np.mean([detector.flag(embed(s)).mean() for s in held_out])),
        "mean_ratio_clean": float(np.mean([detector.ratio(embed(s)).mean() for s in held_out])),
    }
    print(f"clean frames: {out['false_flag_rate_clean']:.1%} flagged, mean ratio {out['mean_ratio_clean']:.2f}")
    for name, (fn, strengths) in SWEEPS.items():
        rows = []
        for strength in strengths:
            flags = [detector.flag(embed(s, fn, strength)).mean() for s in held_out]
            ratios = [float(detector.ratio(embed(s, fn, strength)).mean()) for s in held_out]
            rows.append({"strength": strength, "flag_rate": float(np.mean(flags)), "mean_ratio": float(np.mean(ratios))})
        out[name] = rows
        print(f"{name:15s}", "  ".join(f"{r['strength']:g}:{r['flag_rate']:.0%}" for r in rows))
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
