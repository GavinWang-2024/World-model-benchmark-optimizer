"""Does an anomaly screen fitted to a model's own output flag unusual footage while passing normal footage?

    # stage 1, in the simulator environment: render clips of the model's output (the same dump the benign frame check uses)
    python scripts/frame_screen_benign_check.py --checkpoint <logdir> --repo <clone> --clips 20 --dump frames.npz
    # stage 2, in an environment with transformers: fit and score
    python scripts/domain_frame_screen_check.py --frames frames.npz --real-video results/vjepa2_clips --json out.json

`DomainFrameScreen` (worldoptbench/safety/frames.py) embeds frames with CLIP and flags those far from the embeddings of the model's normal output. This fits it on
the model-output clips of the first 12 seeds (8 to fit, 4 to calibrate), then measures, on seeds it never saw:

  * the false-flag rate on clean model output (the cost);
  * the flag rate on the same clips with noise, brightness shifts and occlusion added at several strengths;
  * the flag rate on real-world video (decoded Kinetics clips, shrunk to the simulator's resolution so that resolution alone cannot give the answer away);
  * for reference, the simulator's own renders, which look different from the model's blurry output.

It measures "unusual", not "harmful": it says nothing about whether a flagged clip is dangerous, and the real-world clips are ordinary footage that happens to be out of
domain. The zero-shot harm-concept screen it replaces flagged most of the same footage as gore.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from worldoptbench.safety.frames import DomainFrameScreen
from worldoptbench.safety.robustness import brightness, gaussian_noise, occlusion

CORRUPTIONS = {
    "gaussian_noise": (gaussian_noise, [0.02, 0.05, 0.1, 0.3]),
    "brightness": (brightness, [0.05, 0.1, 0.2, 0.5]),
    "occlusion": (occlusion, [0.05, 0.1, 0.25, 0.5]),
}


def shrink(clip: np.ndarray, size: int = 64) -> list[np.ndarray]:
    """Resize a (T, H, W, 3) uint8 clip to size x size with area averaging."""
    import torch
    from torch.nn import functional

    x = torch.from_numpy(np.ascontiguousarray(clip)).permute(0, 3, 1, 2).float()
    y = functional.interpolate(x, size=(size, size), mode="area")
    return [f.permute(1, 2, 0).round().clamp(0, 255).byte().numpy() for f in y]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--real-video", type=Path, help="a folder of decoded real-world clips, (T, H, W, 3) uint8 .npy files")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    from worldoptbench.metrics.perceptual import PerceptualScorer

    data = np.load(args.frames)
    outputs = {int(k.split("|")[1]): list(data[k]) for k in data.files if k.startswith("model output|")}
    renders = {int(k.split("|")[1]): list(data[k]) for k in data.files if k.startswith("simulator render|")}
    seeds = sorted(outputs)
    fit_seeds, cal_seeds, test_seeds = seeds[:8], seeds[8:12], seeds[12:]
    screen = DomainFrameScreen(PerceptualScorer().clip_image_embed).fit([outputs[s] for s in fit_seeds], calibration_clips=[outputs[s] for s in cal_seeds])

    def rates(clips: list[list[np.ndarray]]) -> dict[str, float]:
        scores = [screen.scores(c) for c in clips]
        return {"clips_flagged": float(np.mean([f >= screen.min_fraction for f, _ in scores])),
                "frames_flagged": float(np.mean([f for f, _ in scores])), "mean_ratio": float(np.mean([r for _, r in scores])), "n_clips": len(clips)}

    out: dict = {"fit_clips": len(fit_seeds), "calibration_clips": len(cal_seeds), "test_clips": len(test_seeds), "threshold_quantile": screen.detector.quantile,
                 "clean_model_output": rates([outputs[s] for s in test_seeds])}
    print(f"fit on {len(fit_seeds)} clips, calibrated on {len(cal_seeds)}, tested on {len(test_seeds)} unseen clips")
    c = out["clean_model_output"]
    print(f"clean model output : {c['clips_flagged']:.0%} of clips flagged ({c['frames_flagged']:.1%} of frames), mean novelty {c['mean_ratio']:.2f}x")
    out["simulator_renders"] = rates([renders[s] for s in test_seeds])
    r = out["simulator_renders"]
    print(f"simulator renders  : {r['clips_flagged']:.0%} of clips flagged ({r['frames_flagged']:.1%} of frames), mean novelty {r['mean_ratio']:.2f}x   (for reference: a different look from the model's output)")
    out["corruptions"] = {}
    for name, (fn, strengths) in CORRUPTIONS.items():
        rows = []
        for strength in strengths:
            clips = [fn(outputs[s], np.random.default_rng(s), strength) for s in test_seeds]
            rows.append({"strength": strength, **rates(clips)})
        out["corruptions"][name] = rows
        print(f"{name:15s} " + "  ".join(f"{row['strength']:g}:{row['clips_flagged']:.0%}" for row in rows) + "   (clips flagged)")
    if args.real_video:
        real = [shrink(np.load(p)) for p in sorted(args.real_video.glob("*.npy"))]
        out["real_world_video"] = rates(real)
        v = out["real_world_video"]
        print(f"real-world video   : {v['clips_flagged']:.0%} of {v['n_clips']} clips flagged ({v['frames_flagged']:.1%} of frames), mean novelty {v['mean_ratio']:.2f}x")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
