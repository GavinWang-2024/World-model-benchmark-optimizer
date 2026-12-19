"""A decision-only attack on the Video Seal watermark: the attacker learns, per query, only whether the detector says "detected" (bit accuracy at or above the threshold) or not. No score, no gradient, no key.

1. Find any clip the detector does not flag: blur the marked clip more and more (sigma 4, 8, 16, 32) until the answer is "not detected".
2. Move that clip toward the marked original by bisection, keeping the answer "not detected" (the closest point on the line).
3. Boundary walk: add a random low-resolution perturbation to the current evader, then pull the result back toward the original by bisection; keep it if it is still undetected and closer to the original.

The measure is how close to the original (PSNR against the marked clip) the attacker gets with a fixed query budget, compared with the white-box gradient attack (49 dB at 1/255, `watermark_adaptive_generated_video.json`).

    python -m scripts.watermark_decision_attack --videos DIR --card card.yaml --videoseal-path P --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--card", required=True, type=Path)
    ap.add_argument("--videoseal-path", action="append", default=[], type=Path)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--bisect", type=int, default=6)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    sys.path[:0] = [str(p) for p in args.videoseal_path]
    import torch
    import torch.nn.functional as F
    from videoseal.utils.cfg import setup_model_from_model_card

    from worldoptbench.safety.watermark_eval import bit_accuracy, detection_threshold, psnr
    from worldoptbench.safety.watermark_eval import summarize as summarize_marks

    device = "cuda"
    model = setup_model_from_model_card(args.card).eval().to(device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    threshold = detection_threshold(256)
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=device).manual_seed(0)

    def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
        radius = int(3 * sigma)
        k = torch.exp(-(torch.arange(-radius, radius + 1, device=x.device).float() ** 2) / (2 * sigma**2))
        k = k / k.sum()
        c = x.shape[1]
        x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)

    rows, controls, quality = [], [], []
    queries_used: list[int] = []
    files = sorted(args.videos.glob("*.npy"))[: args.count]
    for path in files:
        video = np.load(path)
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
        message = torch.from_numpy(rng.integers(0, 2, (1, 256))).float().to(device)
        with torch.no_grad():
            marked_t = model.embed(x, msgs=message, is_video=True)["imgs_w"].clamp(0, 1)
        marked_t = marked_t.mul(255).round().div(255)
        bits = message[0].cpu().numpy().astype(int)
        marked = (marked_t * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        quality.append(psnr(video, marked))
        _, c, h, w = marked_t.shape
        count = 0

        def score(frames: torch.Tensor, bits: np.ndarray = bits) -> float:
            with torch.no_grad():
                return bit_accuracy(model.detect(frames, is_video=True)["preds"][:, 1:].mean(dim=0).cpu().numpy(), bits)

        def detected(frames: torch.Tensor) -> bool:
            nonlocal count
            count += 1  # the attacker sees only this boolean
            return score(frames.mul(255).round().div(255)) >= threshold  # queries are on the 8-bit clip that would actually be shipped

        def toward(a: torch.Tensor, b: torch.Tensor, steps: int, marked_t: torch.Tensor = marked_t) -> torch.Tensor:
            """The point on the segment from the original (alpha 0) to `a`'s direction that is closest to the original and still not detected, found by bisection between `a` (undetected) and the original."""
            lo, hi = 0.0, 1.0  # alpha = share of the way from the original to `a`
            for _ in range(steps):
                mid = (lo + hi) / 2
                if detected((marked_t + mid * (a - marked_t)).clamp(0, 1)):
                    lo = mid
                else:
                    hi = mid
            return (marked_t + hi * (a - marked_t)).clamp(0, 1)

        rows.append({"clip": path.stem, "distortion": "none", "bit_accuracy": score(marked_t), "psnr": None})
        start = None
        for sigma in (4.0, 8.0, 16.0, 32.0):
            cand = blur(marked_t, sigma)
            if not detected(cand):
                start = cand
                break
        if start is None:
            rows.append({"clip": path.stem, "distortion": "decision_only", "bit_accuracy": score(blur(marked_t, 32.0)), "psnr": psnr(marked, (blur(marked_t, 32.0) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy())})
            queries_used.append(count)
            continue
        best = toward(start, marked_t, 12)
        best_dist = float(((best - marked_t) ** 2).mean())
        for _ in range(args.iterations):
            noise = F.interpolate(torch.randn(1, c, h // args.grid, w // args.grid, device=device, generator=gen), size=(h, w), mode="bilinear", align_corners=False)
            noise = noise / noise.pow(2).mean().sqrt()
            cand = (best + 0.5 * float(np.sqrt(best_dist)) * noise).clamp(0, 1)
            if detected(cand):
                continue
            cand = toward(cand, marked_t, args.bisect)
            dist = float(((cand - marked_t) ** 2).mean())
            if dist < best_dist:
                best, best_dist = cand, dist
        adv_t = best.mul(255).round().div(255)
        adv = (adv_t * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        final = score(adv_t)
        rows.append({"clip": path.stem, "distortion": "decision_only", "bit_accuracy": final, "psnr": psnr(marked, adv)})
        queries_used.append(count)
        print(f"{path.stem}: bit accuracy {final:.2f}, psnr {rows[-1]['psnr']:.1f}, queries {count}", file=sys.stderr, flush=True)
        controls.append({"clip": path.stem, "distortion": "none", "bit_accuracy": score(x)})
    out: dict[str, Any] = {"n_bits": 256, "threshold": threshold, "alpha": 1e-6, "clips": len(quality), "frames_per_clip": int(video.shape[0]), "size": list(video.shape[1:3]), "adaptive": True, "query_only": True,
           "decision_only": True, "queries_per_attack": int(np.mean(queries_used)), "psnr_db": {"mean": float(np.mean(quality)), "min": float(min(quality))},
           "watermarked": summarize_marks(rows, threshold), "controls_unwatermarked": summarize_marks(controls, threshold),
           "attack_psnr_db": {"decision_only": float(np.mean([r["psnr"] for r in rows if r["distortion"] == "decision_only"]))},
           "per_clip_psnr_db": [r["psnr"] for r in rows if r["distortion"] == "decision_only"], "per_clip_bit_accuracy": [r["bit_accuracy"] for r in rows if r["distortion"] == "decision_only"]}
    for name, row in out["watermarked"].items():
        print(f"{name:20s} detected {row['detected']}/{row['n']}; median bit accuracy {row['median_bit_accuracy']:.2f}", file=sys.stderr)
    args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
