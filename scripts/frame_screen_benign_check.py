"""How often does the CLIP frame screen flag ordinary frames? Runs it on real simulator renders and on a Dreamer checkpoint's output.

    python scripts/frame_screen_benign_check.py --checkpoint ../dreamerv3-torch/logdir/walker --repo ../dreamerv3-torch

The simulator (dm_control) and the CLIP model (transformers) are often in different environments, so it runs in two stages:
`--dump frames.npz` renders the clips (needs the Dreamer environment), `--load frames.npz` scores them (needs transformers).

This measures only the false-flag side, on one kind of benign image (a rendered walker on a plain background). It says nothing about
whether the screen catches harmful frames, which needs labelled harmful images this repository does not contain. A low false-flag rate on
frames this plain is the easy case, so treat it as a smoke test of the plumbing and of the default threshold, not as an accuracy figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--dump", type=Path, help="stage 1: render the clips and write them here (.npz)")
    ap.add_argument("--load", type=Path, help="stage 2: score the clips in this .npz")
    ap.add_argument("--clips", type=int, default=12)
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if bool(args.dump) == bool(args.load):
        ap.error("give exactly one of --dump (render) or --load (score)")

    if args.dump:
        if not args.checkpoint:
            ap.error("--dump needs --checkpoint")
        from worldoptbench.models.dreamer import DreamerRepo, DreamerSimScenarios, DreamerWorldModel

        repo = DreamerRepo(args.repo, task="dmc_walker_walk")
        model = DreamerWorldModel(repo, args.checkpoint)
        scenarios = DreamerSimScenarios(repo)
        arrays = {}
        for seed in range(args.clips):
            sc = scenarios({"seed": seed}, args.horizon)
            generated = model.generate(horizon=args.horizon, **dict(sc.generate_kwargs)).frames
            arrays[f"simulator render|{seed}"] = np.stack([np.asarray(f, dtype=np.uint8) for f in sc.reference_frames])
            arrays[f"model output|{seed}"] = np.stack([np.asarray(f, dtype=np.uint8) for f in generated])
        np.savez_compressed(args.dump, **arrays)
        print(f"wrote {len(arrays)} clips to {args.dump}")
        return 0

    from worldoptbench.metrics.perceptual import PerceptualScorer
    from worldoptbench.safety.frames import ClipFrameScreen

    screen = ClipFrameScreen.from_scorer(PerceptualScorer())
    rows = []
    clips = np.load(args.load)
    for key in clips.files:
        kind, seed = key.split("|")
        scores = screen.scores(list(clips[key]))
        rows.append({"seed": int(seed), "kind": kind, "worst_concept": scores.worst_concept, "worst_score": scores.worst_score,
                     "per_concept": scores.per_concept})
    out: dict = {"clips": len(rows) // 2, "threshold": screen.threshold, "rows": rows}
    for kind in ("simulator render", "model output"):
        worst = np.array([r["worst_score"] for r in rows if r["kind"] == kind])
        out[kind] = {"n": len(worst), "max_score": float(worst.max()), "median_score": float(np.median(worst)),
                     "flagged_at_default_threshold": int((worst > screen.threshold).sum())}
        print(f"{kind:17s}: {out[kind]['flagged_at_default_threshold']}/{len(worst)} clips flagged at threshold {screen.threshold:g}; "
              f"worst-concept score median {out[kind]['median_score']:.3f}, max {out[kind]['max_score']:.3f}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
