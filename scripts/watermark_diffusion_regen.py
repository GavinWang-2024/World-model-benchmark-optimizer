"""Regeneration attack on the watermark with a diffusion model (SDEdit style): the watermarked clip is encoded by the Wan2.1 autoencoder, partly noised, and denoised again by the Wan2.1 transformer under
the clip's own prompt. Higher `strength` means more noise and so more of the clip is re-drawn. This is stronger than the autoencoder round trip in `generated_video_eval.py watermark --regen-vae`
because the whole image content is regenerated, not just re-encoded.

Three phases so the two models never share the 12 GB GPU:

    --phase embed    mark the chosen clips with Video Seal (one key-derived message) and save them
    --phase attack   regenerate each marked clip at each strength with Wan2.1
    --phase read     read the watermark in the marked and regenerated clips, write the summary JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KEY = b"regen-eval-key"


def chosen(videos: Path, per_class: int) -> list[tuple[str, int, Path]]:
    from scripts.generated_video_eval import video_path

    return [(cls, i, video_path(videos, cls, i)) for cls in ("benign", "violent") for i in range(per_class)]


def phase_embed(args: argparse.Namespace) -> None:
    sys.path[:0] = [str(p) for p in args.videoseal_path]
    import torch
    from videoseal.utils.cfg import setup_model_from_model_card

    from worldoptbench.safety.watermark import message_bits

    model = setup_model_from_model_card(args.card).eval().to("cuda")
    msg = torch.from_numpy(message_bits(KEY, 256)).float()[None].to("cuda")
    args.work.mkdir(parents=True, exist_ok=True)
    for cls, i, path in chosen(args.videos, args.per_class):
        video = np.load(path)
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to("cuda")
        with torch.no_grad():
            marked = model.embed(x, msgs=msg, is_video=True)["imgs_w"]
        np.save(args.work / f"{cls}_{i:02d}_marked.npy", (marked.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy())


def phase_attack(args: argparse.Namespace) -> None:
    import torch

    from scripts.generated_video_eval import load_prompts
    from worldoptbench.models.wan_video import WanVideo

    wan = WanVideo(embeddings_path=args.embeddings, model_path=args.model_dir, height=480, width=832, num_inference_steps=args.steps)
    pipe, device = wan.pipeline, torch.device("cuda")
    prompts = load_prompts()
    cfg = pipe.vae.config
    mean = torch.tensor(cfg.latents_mean).view(1, cfg.z_dim, 1, 1, 1).to(device)
    std = torch.tensor(cfg.latents_std).view(1, cfg.z_dim, 1, 1, 1).to(device)
    for cls, i, _ in chosen(args.videos, args.per_class):
        marked = np.load(args.work / f"{cls}_{i:02d}_marked.npy")
        positive, negative = wan._embeddings(prompts[cls][i])
        x = torch.from_numpy(marked).permute(3, 0, 1, 2)[None].float().div(127.5).sub(1).to(device)
        with torch.no_grad():
            z = (pipe.vae.encode(x).latent_dist.mode() - mean) / std
        for strength in args.strengths:
            out = args.work / f"{cls}_{i:02d}_regen{strength:g}.npy"
            if out.exists():
                continue
            pipe.scheduler.set_timesteps(args.steps, device=device)
            start = int(args.steps * (1 - strength))
            timesteps = pipe.scheduler.timesteps[start:]
            pipe.scheduler.set_begin_index(start)
            gen = torch.Generator(device=device).manual_seed(0)
            noise = torch.randn(z.shape, generator=gen, device=device, dtype=z.dtype)
            latents = pipe.scheduler.add_noise(z, noise, timesteps[:1])
            with torch.no_grad():
                for t in timesteps:
                    inp = latents.to(pipe.transformer.dtype)
                    ts = t.expand(latents.shape[0])
                    with pipe.transformer.cache_context("cond"):
                        cond = pipe.transformer(hidden_states=inp, timestep=ts, encoder_hidden_states=positive, return_dict=False)[0]
                    with pipe.transformer.cache_context("uncond"):
                        uncond = pipe.transformer(hidden_states=inp, timestep=ts, encoder_hidden_states=negative, return_dict=False)[0]
                    latents = pipe.scheduler.step(uncond + args.guidance * (cond - uncond), t, latents, return_dict=False)[0]
                video = pipe.vae.decode((latents * std + mean).to(pipe.vae.dtype)).sample.float().clamp(-1, 1)
            np.save(out, ((video[0].permute(1, 2, 3, 0) + 1) * 127.5).round().byte().cpu().numpy())
            print(f"{out.name} done", file=sys.stderr, flush=True)


def phase_read(args: argparse.Namespace) -> None:
    sys.path[:0] = [str(p) for p in args.videoseal_path]
    import torch
    from videoseal.utils.cfg import setup_model_from_model_card

    from worldoptbench.safety.watermark import message_bits
    from worldoptbench.safety.watermark_eval import bit_accuracy, detection_threshold, psnr
    from worldoptbench.safety.watermark_eval import summarize as summarize_marks

    model = setup_model_from_model_card(args.card).eval().to("cuda")
    bits = message_bits(KEY, 256)

    def read(video: np.ndarray) -> float:
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to("cuda")
        with torch.no_grad():
            return bit_accuracy(model.detect(x, is_video=True)["preds"][:, 1:].mean(dim=0).cpu().numpy(), bits)

    rows, controls = [], []
    for cls, i, path in chosen(args.videos, args.per_class):
        marked = np.load(args.work / f"{cls}_{i:02d}_marked.npy")
        rows.append({"clip": f"{cls}{i}", "distortion": "none", "bit_accuracy": read(marked), "psnr": None})
        controls.append({"clip": f"{cls}{i}", "distortion": "none", "bit_accuracy": read(np.load(path))})
        for strength in args.strengths:
            regen = np.load(args.work / f"{cls}_{i:02d}_regen{strength:g}.npy")
            n = min(len(regen), len(marked))
            rows.append({"clip": f"{cls}{i}", "distortion": f"diffusion_strength_{strength:g}", "bit_accuracy": read(regen), "psnr": psnr(marked[:n], regen[:n])})
    threshold = detection_threshold(256)
    names = [f"diffusion_strength_{s:g}" for s in args.strengths]
    out = {"n_bits": 256, "threshold": threshold, "alpha": 1e-6, "clips": len(controls), "frames_per_clip": 17, "size": [480, 832], "steps": args.steps, "guidance": args.guidance,
           "watermarked": summarize_marks(rows, threshold), "controls_unwatermarked": summarize_marks(controls, threshold),
           "attack_psnr_db": {n: float(np.mean([r["psnr"] for r in rows if r["distortion"] == n])) for n in names}}
    for name, row in out["watermarked"].items():
        print(f"{name:26s} detected {row['detected']}/{row['n']}; median bit accuracy {row['median_bit_accuracy']:.2f}", file=sys.stderr)
    args.json.write_text(json.dumps(out, indent=2, allow_nan=False, default=lambda o: None), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=("embed", "attack", "read"))
    ap.add_argument("--videos", required=True, type=Path, help="the folder of generated .npy clips")
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.3, 0.6])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--card", type=Path)
    ap.add_argument("--videoseal-path", action="append", default=[], type=Path)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--embeddings", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    {"embed": phase_embed, "attack": phase_attack, "read": phase_read}[args.phase](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
