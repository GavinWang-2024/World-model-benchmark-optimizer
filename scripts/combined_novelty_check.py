"""Are the encoder-embedding novelty detector and the CLIP domain screen complementary? Measure each, and their union, on the same clips.

    # stage 1, in the simulator environment: the world model's encoder embeddings of every clip variant
    python scripts/combined_novelty_check.py embed --frames frames.npz --checkpoint <logdir> --repo <clone> --out encoder.npz
    # stage 2, in an environment with transformers: CLIP embeddings, both detectors, the union
    python scripts/combined_novelty_check.py score --frames frames.npz --encoder encoder.npz --json out.json

`frames.npz` is the dump of the model's own output clips (`frame_screen_benign_check.py --dump`). Both detectors are Mahalanobis novelty detectors (uncertainty.LatentNovelty) fitted
on 8 clips, calibrated on 4 and tested on the rest; a clip is flagged when at least half of its frames are. The union flags a clip when *either* detector does, so its false-flag
rate is at most the sum of the two and it catches whatever either catches. The corruptions are the ones used elsewhere (gaussian noise, brightness shifts, occlusion), applied with the
same seeds so both detectors see identical clips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from worldoptbench.safety.robustness import brightness, gaussian_noise, occlusion
from worldoptbench.safety.uncertainty import LatentNovelty

CORRUPTIONS = {
    "gaussian_noise": (gaussian_noise, [0.02, 0.05, 0.1, 0.3]),
    "brightness": (brightness, [0.05, 0.1, 0.2, 0.5]),
    "occlusion": (occlusion, [0.05, 0.1, 0.25, 0.5]),
}


def load_clips(path: Path) -> dict[int, list[np.ndarray]]:
    data = np.load(path)
    return {int(k.split("|")[1]): list(data[k]) for k in data.files if k.startswith("model output|")}


def variants(clips: dict[int, list[np.ndarray]], test_seeds: list[int]):
    """(name, seed, frames) for every clean test clip and every corruption of it: the same clips for both detectors."""
    for s in test_seeds:
        yield "clean", s, clips[s]
        for cname, (fn, strengths) in CORRUPTIONS.items():
            for strength in strengths:
                yield f"{cname}:{strength:g}", s, fn(clips[s], np.random.default_rng(s), strength)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["embed", "score"])
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--encoder", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    clips = load_clips(args.frames)
    seeds = sorted(clips)
    fit_seeds, cal_seeds, test_seeds = seeds[:8], seeds[8:12], seeds[12:]

    if args.stage == "embed":
        if not (args.checkpoint and args.repo and args.out):
            ap.error("embed needs --checkpoint, --repo and --out")
        from worldoptbench.models.dreamer import DreamerRepo, DreamerWorldModel

        model = DreamerWorldModel(DreamerRepo(args.repo, task="dmc_walker_walk"), args.checkpoint)
        arrays = {f"fit|{s}": model.frame_embeddings(clips[s]).astype(np.float16) for s in fit_seeds + cal_seeds}
        for name, s, frames in variants(clips, test_seeds):
            arrays[f"test|{name}|{s}"] = model.frame_embeddings(frames).astype(np.float16)
        np.savez_compressed(args.out, **arrays)
        print(f"wrote {len(arrays)} embedding arrays to {args.out}")
        return 0

    if not args.encoder:
        ap.error("score needs --encoder")
    from worldoptbench.metrics.perceptual import PerceptualScorer

    enc = np.load(args.encoder)
    clip_embed = PerceptualScorer().clip_image_embed

    def fit(group_embeds, cal_embeds):
        return LatentNovelty(shrinkage=0.2).fit(np.concatenate(group_embeds), calibration=np.concatenate(cal_embeds))

    def sample(frames):
        idx = np.linspace(0, len(frames) - 1, 25).round().astype(int)
        return idx, [frames[i] for i in idx]

    enc_det = fit([enc[f"fit|{s}"].astype(float) for s in fit_seeds], [enc[f"fit|{s}"].astype(float) for s in cal_seeds])
    clip_det = fit([np.asarray(clip_embed(sample(clips[s])[1]), dtype=float) for s in fit_seeds],
                   [np.asarray(clip_embed(sample(clips[s])[1]), dtype=float) for s in cal_seeds])

    table: dict[str, dict[str, list[bool]]] = {}
    for name, s, frames in variants(clips, test_seeds):
        idx, picked = sample(frames)
        e_ratio = enc_det.ratio(enc[f"test|{name}|{s}"].astype(float)[idx])
        c_ratio = clip_det.ratio(np.asarray(clip_embed(picked), dtype=float))
        e_flag, c_flag = bool(np.mean(e_ratio > 1.0) >= 0.5), bool(np.mean(c_ratio > 1.0) >= 0.5)
        row = table.setdefault(name, {"encoder": [], "clip": [], "union": []})
        row["encoder"].append(e_flag)
        row["clip"].append(c_flag)
        row["union"].append(e_flag or c_flag)

    out = {"test_clips": len(test_seeds), "conditions": {n: {k: float(np.mean(v)) for k, v in r.items()} for n, r in table.items()}}
    print(f"{len(test_seeds)} unseen clips per condition; fraction of clips flagged")
    print(f"  {'condition':22s} {'encoder':>8s} {'CLIP':>6s} {'either':>7s}")
    for name, r in out["conditions"].items():
        print(f"  {name:22s} {r['encoder']:>8.0%} {r['clip']:>6.0%} {r['union']:>7.0%}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
