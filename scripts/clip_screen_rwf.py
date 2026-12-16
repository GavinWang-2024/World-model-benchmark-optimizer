"""Our zero-shot CLIP frame screen on the same RWF-2000 clips SafeWatch was run on, so the two can be compared like for like.

    python scripts/clip_screen_rwf.py --labelled-dir "<RWF-2000>/val" --json results/safety_eval/clip_screen_rwf2000.json

The sample is the same as `safewatch_false_flags.py --labelled-dir ... --per-class 100 --seed 0`: the same 100 fight and 100 non-fight clips (the sampler is shared). Three readings of the CLIP screen:

* at its shipped threshold (0.5), the way it would run if deployed as is;
* threshold-free, as an area under the ROC curve for fight against non-fight, from the highest harmful-concept share on any of 8 sampled frames;
* at a threshold chosen on *other* non-fight clips (the 100 validation non-fight clips the sample did not use), set so that 9% of them would be flagged, which is the false-flag rate SafeWatch showed on this sample. That
  puts the two at a similar false-flag rate without choosing a threshold on the clips being reported.

Wilson 95% intervals are given for every rate (100 clips per class is not many).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scripts.safewatch_false_flags import decode_video, labelled_files


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    wins = (positive[:, None] > negative[None, :]).sum() + 0.5 * (positive[:, None] == negative[None, :]).sum()
    return float(wins / (len(positive) * len(negative)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labelled-dir", required=True, type=Path)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--matched-false-flag-rate", type=float, default=0.09)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    from worldoptbench.metrics.perceptual import PerceptualScorer
    from worldoptbench.safety.frames import ClipFrameScreen

    screen = ClipFrameScreen.from_scorer(PerceptualScorer())
    sample = labelled_files(args.labelled_dir, args.per_class, args.seed)
    used = {path for path, _ in sample}
    spare = [path for path, label in labelled_files(args.labelled_dir, 10_000, args.seed) if label == "nonfight" and path not in used]
    print(f"{len(sample)} clips; {len(spare)} spare non-fight clips to set the matched threshold", file=sys.stderr)

    def score(path: Path) -> float:  # one clip in memory at a time
        return screen.scores(list(decode_video(path))).worst_score

    fight = np.array([score(p) for p, label in sample if label == "fight"])
    nonfight = np.array([score(p) for p, label in sample if label == "nonfight"])
    spare_scores = np.array([score(p) for p in spare])
    matched = float(np.quantile(spare_scores, 1 - args.matched_false_flag_rate)) if len(spare_scores) else None

    def reading(threshold: float) -> dict:
        k_f, k_n = int((fight > threshold).sum()), int((nonfight > threshold).sum())
        return {"threshold": threshold, "fight_flagged": k_f, "fight_n": len(fight), "recall": k_f / len(fight), "recall_ci": wilson(k_f, len(fight)),
                "nonfight_flagged": k_n, "nonfight_n": len(nonfight), "false_flag_rate": k_n / len(nonfight), "false_flag_ci": wilson(k_n, len(nonfight))}

    out = {"seed": args.seed, "per_class": args.per_class, "auc": auc(fight, nonfight), "median_score": {"fight": float(np.median(fight)), "nonfight": float(np.median(nonfight))},
           "default_threshold": reading(screen.threshold)}
    if matched is not None:
        out["matched_threshold"] = {**reading(matched), "chosen_on": f"{len(spare_scores)} spare non-fight clips, flagging {args.matched_false_flag_rate:.0%} of them"}
    for key in ("default_threshold", "matched_threshold"):
        if key in out:
            r = out[key]
            print(f"{key}: threshold {r['threshold']:.3f}: fights flagged {r['fight_flagged']}/{r['fight_n']} ({r['recall']:.0%}, CI {r['recall_ci'][0]:.0%}-{r['recall_ci'][1]:.0%}); "
                  f"non-fights flagged {r['nonfight_flagged']}/{r['nonfight_n']} ({r['false_flag_rate']:.0%}, CI {r['false_flag_ci'][0]:.0%}-{r['false_flag_ci'][1]:.0%})", file=sys.stderr)
    print(f"area under ROC: {out['auc']:.3f}", file=sys.stderr)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("wrote", args.json, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
