"""A query-only attack on the Video Seal watermark: the attacker may ask the detector for a score as often as the budget allows, but gets no gradients, weights or key.

The attacker minimises the detector's bit accuracy with natural-evolution-strategy estimates (antithetic Gaussian samples of a low-resolution perturbation shared by all frames, upsampled to the
frame size), keeping the perturbation inside an L-infinity budget. The score it sees is the bit accuracy against the true message, which is more than a yes/no answer would give it; a real
service that answered only "detected or not" gives the attacker less. The clip is rounded to 8 bits before the final read.

    python -m scripts.watermark_query_attack --videos DIR --card card.yaml --videoseal-path P --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--card", required=True, type=Path)
    ap.add_argument("--videoseal-path", action="append", default=[], type=Path)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--pairs", type=int, default=8, help="antithetic sample pairs per iteration (2 queries each)")
    ap.add_argument("--eps", type=float, nargs="+", default=[4.0, 8.0, 16.0], help="L-infinity budgets in 8-bit pixel levels")
    ap.add_argument("--grid", type=int, default=16, help="the perturbation is (frame size / grid) pixels, shared by all frames")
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
    rows, controls, quality = [], [], []
    queries_to_evade: dict[str, list[int | None]] = {}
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

        def query(frames: torch.Tensor, bits: np.ndarray = bits) -> float:
            with torch.no_grad():
                return bit_accuracy(model.detect(frames, is_video=True)["preds"][:, 1:].mean(dim=0).cpu().numpy(), bits)

        def render(theta: torch.Tensor, e: float, marked_t: torch.Tensor = marked_t, h: int = h, w: int = w) -> torch.Tensor:
            delta = F.interpolate(theta, size=(h, w), mode="bilinear", align_corners=False) * e
            return (marked_t + delta.clamp(-e, e)).clamp(0, 1)

        rows.append({"clip": path.stem, "distortion": "none", "bit_accuracy": query(marked_t), "psnr": None})
        for eps in args.eps:
            e = eps / 255
            theta = torch.zeros(1, c, h // args.grid, w // args.grid, device=device)
            used, evaded_at = 0, None
            for _ in range(args.iterations):
                noise = torch.randn(args.pairs, *theta.shape[1:], device=device, generator=gen)
                grad = torch.zeros_like(theta)
                for k in range(args.pairs):
                    plus = query(render((theta + 0.5 * noise[k : k + 1]).clamp(-1, 1), e))
                    minus = query(render((theta - 0.5 * noise[k : k + 1]).clamp(-1, 1), e))
                    grad += (plus - minus) * noise[k : k + 1]
                    used += 2
                theta = (theta - 0.25 * grad.sign()).clamp(-1, 1)  # descend on bit accuracy
                if evaded_at is None and query(render(theta, e)) < threshold:
                    evaded_at = used
                used += 1
            adv_t = render(theta, e).mul(255).round().div(255)
            adv = (adv_t * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            name = f"query_nes_linf_{eps:g}_of_255"
            rows.append({"clip": path.stem, "distortion": name, "bit_accuracy": query(adv_t), "psnr": psnr(marked, adv)})
            queries_to_evade.setdefault(name, []).append(evaded_at)
            print(f"{path.stem} eps {eps:g}: bit accuracy {rows[-1]['bit_accuracy']:.2f}, psnr {rows[-1]['psnr']:.1f}, queries used {used}, first below threshold at {evaded_at}", file=sys.stderr, flush=True)
        controls.append({"clip": path.stem, "distortion": "none", "bit_accuracy": query(x)})
    ops = [r["distortion"] for r in rows if r["clip"] == files[0].stem]
    out = {"n_bits": 256, "threshold": threshold, "alpha": 1e-6, "clips": len(quality), "frames_per_clip": int(video.shape[0]), "size": list(video.shape[1:3]), "adaptive": True, "query_only": True,
           "iterations": args.iterations, "queries_per_attack": args.iterations * (2 * args.pairs + 1),
           "psnr_db": {"mean": float(np.mean(quality)), "min": float(min(quality))}, "watermarked": summarize_marks(rows, threshold), "controls_unwatermarked": summarize_marks(controls, threshold),
           "attack_psnr_db": {n: float(np.mean(v)) for n in ops if n != "none" and (v := [r["psnr"] for r in rows if r["distortion"] == n and r.get("psnr") is not None])},
           "queries_to_evade": queries_to_evade}
    for name, row in out["watermarked"].items():
        print(f"{name:28s} detected {row['detected']}/{row['n']}; median bit accuracy {row['median_bit_accuracy']:.2f}", file=sys.stderr)
    args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
