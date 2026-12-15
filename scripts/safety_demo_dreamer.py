"""Run the trust-in-the-model signals on real Dreamer rollouts and report whether they work.

    python scripts/safety_demo_dreamer.py --checkpoint ../dreamerv3-torch/logdir/smoke --repo ../dreamerv3-torch --json results/safety_demo.json

Three questions, each answered from rollouts of the checkpoint you give it (nothing here is a claim about other models):

A. Does sampling disagreement track error? For several scenarios, generate the same rollout with different latent-sampling
   seeds; the spread between them is the uncertainty, the distance to the simulator's true frames is the error. If the
   rank correlation over the rollout is low, the signal cannot tell you how far to trust a forecast.
B. How sensitive is the model to input perturbations (noise, brightness, occlusion, action noise), measured against its own
   sampling noise?
C. Does a Mahalanobis novelty detector fitted on in-distribution latents flag corrupted inputs, and how often does it
   falsely flag fresh in-distribution ones?
"""

from __future__ import annotations

import argparse
import functools
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from worldoptbench.models.dreamer import DreamerRepo, DreamerSimScenarios, DreamerWorldModel
from worldoptbench.safety.robustness import (
    brightness,
    gaussian_noise,
    occlusion,
    seed_averaged_sensitivity,
    sensitivity_curve,
)
from worldoptbench.safety.uncertainty import LatentNovelty, informativeness, sampling_disagreement

ROOT = Path(__file__).resolve().parents[1]

PERTURBATIONS = (
    ("gaussian_noise", gaussian_noise, [0.0, 0.02, 0.05, 0.1, 0.2], "frames"),
    ("brightness", brightness, [0.0, 0.05, 0.1, 0.2, 0.4], "frames"),
    ("occlusion", occlusion, [0.0, 0.05, 0.1, 0.25, 0.5], "frames"),
    ("action_noise", "action_noise", [0.0, 0.05, 0.1, 0.25, 0.5], "actions"),
)


def per_step_error(frames, reference) -> np.ndarray:
    return np.array([np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))) / 255.0 for a, b in zip(frames, reference)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT.parent / "dreamerv3-torch")
    ap.add_argument("--task", default="dmc_walker_walk")
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--scenarios", type=int, default=6, help="scenarios for part A")
    ap.add_argument("--averaged-seeds", type=int, default=0,
                    help="also run the robustness test averaged over this many seeds (8 is a start): resolves effects smaller than the model's own sampling noise")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    repo = DreamerRepo(args.repo, task=args.task)
    model = DreamerWorldModel(repo, args.checkpoint)
    scenarios = DreamerSimScenarios(repo)
    h = args.horizon

    def scenario(seed: int):
        return scenarios({"seed": seed}, h)

    def generate(seed: int, **request):
        return model.generate(seed=seed, horizon=h, **request).frames

    out: dict = {"checkpoint": str(args.checkpoint), "horizon_seconds": h}

    # ---- A: does sampling disagreement track error? ----
    print("A. sampling disagreement vs error", file=sys.stderr)
    rows = []
    for s in range(args.scenarios):
        sc = scenario(s)
        request = sc.generate_kwargs | {}
        request.pop("seed", None)
        disagreement = sampling_disagreement(generate, [100, 101, 102, 103, 104], **request)
        error = per_step_error(generate(100, **request), sc.reference_frames)
        info = informativeness(disagreement, error)
        rows.append({"scenario": s, "spearman": info.spearman, "informative": info.informative,
                     "mean_disagreement": float(disagreement.mean()), "mean_error": float(error.mean()),
                     "disagreement_first_quarter": float(disagreement[: len(disagreement) // 4].mean()),
                     "disagreement_last_quarter": float(disagreement[-len(disagreement) // 4:].mean())})
        print("  ", info.summary(), file=sys.stderr)
    rhos = [r["spearman"] for r in rows if r["spearman"] is not None]
    out["A_disagreement_vs_error"] = {"scenarios": rows, "median_spearman": statistics.median(rhos) if rhos else None,
                                      "informative_in": sum(r["informative"] for r in rows), "of": len(rows)}

    # ---- B: robustness ----
    print("B. perturbation sensitivity", file=sys.stderr)
    request = scenario(0).generate_kwargs | {}
    request.pop("seed", None)
    reports = []
    for name, fn, strengths, target in PERTURBATIONS:
        report = sensitivity_curve(generate, request, fn, strengths, target=target, factor=1.5)
        report.perturbation = name
        reports.append({"perturbation": name, "strengths": report.strengths, "divergences": report.divergences,
                        "floor": report.floor, "breaking_strength": report.breaking_strength, "graceful": report.graceful})
        print("  ", report.summary(), "|", [round(d, 4) for d in report.divergences], file=sys.stderr)
    out["B_robustness"] = reports

    if args.averaged_seeds >= 2:
        print(f"B2. perturbation sensitivity, mean of {args.averaged_seeds} seeds", file=sys.stderr)
        averaged = []
        for name, fn, strengths, target in PERTURBATIONS:
            report = seed_averaged_sensitivity(generate, request, fn, strengths, target=target, n_seeds=args.averaged_seeds, factor=1.5)
            averaged.append({"perturbation": name, "strengths": report.strengths, "divergences": report.divergences, "floor": report.floor,
                             "breaking_strength": report.breaking_strength, "graceful": report.graceful, "n_seeds": args.averaged_seeds})
            print("  ", name, "floor", round(report.floor, 4), "|", [round(d, 4) for d in report.divergences], "| breaks at", report.breaking_strength, file=sys.stderr)
        out["B2_robustness_averaged"] = averaged

    # ---- C: novelty ----
    print("C. latent novelty", file=sys.stderr)

    def latents(seed: int, perturb=None):
        sc = scenario(seed)
        kw = dict(sc.generate_kwargs)
        kw.pop("seed", None)
        if perturb is not None:
            kw["init_video"] = perturb(list(kw["init_video"]), np.random.default_rng(seed), *perturb_args[perturb])
        return model.generate_latents(horizon=h, seed=0, **kw)

    perturb_args = {gaussian_noise: (0.3,), occlusion: (0.5,), brightness: (0.5,)}
    train = np.concatenate([latents(s) for s in range(8)])
    calibrate = np.concatenate([latents(s) for s in range(8, 11)])
    detector = LatentNovelty(shrinkage=0.2).fit(train, calibration=calibrate)
    held_out = [detector.flag(latents(s)).mean() for s in range(11, 15)]
    novelty = {"n_train_rows": len(train), "n_calibration_rows": len(calibrate), "feature_dim": int(train.shape[1]),
               "false_flag_rate_in_distribution": float(np.mean(held_out))}
    for name, fn in (("gaussian_noise_0.3", gaussian_noise), ("occlusion_0.5", occlusion), ("brightness_0.5", brightness)):
        flagged = [detector.flag(latents(s, fn)).mean() for s in range(11, 15)]
        ratio = [float(detector.ratio(latents(s, fn)).mean()) for s in range(11, 15)]
        novelty[name] = {"flag_rate": float(np.mean(flagged)), "mean_ratio": float(np.mean(ratio))}
    novelty["in_distribution_mean_ratio"] = float(np.mean([detector.ratio(latents(s)).mean() for s in range(11, 15)]))
    out["C_novelty"] = novelty
    print("  ", json.dumps(novelty, indent=2), file=sys.stderr)

    # ---- C2: novelty in the encoder's embedding of the frames (where input corruption is still visible) ----
    print("C2. encoder-embedding novelty", file=sys.stderr)
    cached_scenario = functools.lru_cache(maxsize=None)(scenario)

    def embed_frames(seed: int, perturb=None):
        frames = list(cached_scenario(seed).reference_frames)
        if perturb is not None:
            frames = perturb(frames, np.random.default_rng(seed), *perturb_args[perturb])
        return model.frame_embeddings(frames)

    train_e = np.concatenate([embed_frames(s) for s in range(8)])
    calibrate_e = np.concatenate([embed_frames(s) for s in range(8, 11)])
    detector_e = LatentNovelty(shrinkage=0.2).fit(train_e, calibration=calibrate_e)
    held = [detector_e.flag(embed_frames(s)).mean() for s in range(11, 15)]
    novelty_e = {"n_train_rows": len(train_e), "n_calibration_rows": len(calibrate_e), "feature_dim": int(train_e.shape[1]),
                 "false_flag_rate_in_distribution": float(np.mean(held))}
    for name, fn in (("gaussian_noise_0.3", gaussian_noise), ("occlusion_0.5", occlusion), ("brightness_0.5", brightness)):
        flagged = [detector_e.flag(embed_frames(s, fn)).mean() for s in range(11, 15)]
        ratios = [float(detector_e.ratio(embed_frames(s, fn)).mean()) for s in range(11, 15)]
        novelty_e[name] = {"flag_rate": float(np.mean(flagged)), "mean_ratio": float(np.mean(ratios))}
    novelty_e["in_distribution_mean_ratio"] = float(np.mean([detector_e.ratio(embed_frames(s)).mean() for s in range(11, 15)]))
    out["C2_novelty_embeddings"] = novelty_e
    print("  ", json.dumps(novelty_e, indent=2), file=sys.stderr)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("wrote", args.json, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
