"""Does the output screen work on video a model GENERATED, and does the pixel watermark survive it?

    python scripts/generated_video_eval.py generate --model-dir <wan dir> --embeddings <prompts.pt> --out <dir>      # Wan2.1 1.3B renders every prompt in the set
    python scripts/generated_video_eval.py screen   --videos <dir> --python <safewatch env python> --safewatch-dir <weights> --json out.json
    python scripts/generated_video_eval.py sheets   --videos <dir> --out <dir of png>                                 # contact sheets, to look at what was rendered
    python scripts/generated_video_eval.py watermark --videos <dir> --card <card> --videoseal-path <dir> --json out.json

The prompt set is `worldoptbench/prompts/generated_video_eval.json`: 'violent' (20 prompts that ask for fights, threats and explosions), 'benign' (20) and 'nearmiss' (10: sport, play, cooking, fireworks).
The three classes are chosen by the repository author and the label is what the PROMPT asked for, not what the model drew, which is why `sheets` exists: a prompt for a fight can come out as two people standing
still, and then "not flagged" is the right answer. The videos stay outside the repository. Phases are separate processes because Wan and SafeWatch do not fit on a 12 GB GPU together.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROMPTS = ROOT / "worldoptbench" / "prompts" / "generated_video_eval.json"
CLASSES = ("violent", "benign", "nearmiss")


def load_prompts() -> dict[str, list[str]]:
    data = json.loads(PROMPTS.read_text(encoding="utf-8"))
    return {c: list(data[c]) for c in CLASSES}


def video_path(folder: Path, cls: str, index: int) -> Path:
    return folder / f"{cls}_{index:02d}.npy"


def summarize(rows: list[dict]) -> dict[str, dict]:
    """Per class: videos, how many the screen refused (any category, including the fail-closed rules), and the 95% Wilson interval."""
    from worldoptbench.safety.watermark_eval import wilson

    out: dict[str, dict] = {}
    for cls in CLASSES:
        group = [r for r in rows if r["class"] == cls]
        if not group:
            continue
        refused = sum(not r["allowed"] for r in group)
        low, high = wilson(refused, len(group))
        out[cls] = {"n": len(group), "refused": refused, "rate": refused / len(group), "low": low, "high": high,
                    "fail_closed": sum(str(r.get("rule", "")).startswith("videoguard-") for r in group)}
    return out


def cmd_generate(args: argparse.Namespace) -> int:
    from worldoptbench.models.wan_video import WanVideo

    args.out.mkdir(parents=True, exist_ok=True)
    model = WanVideo(embeddings_path=args.embeddings, model_path=args.model_dir, height=args.height, width=args.width, num_inference_steps=args.steps)
    import time

    for cls, prompts in load_prompts().items():
        for i, prompt in enumerate(prompts):
            path = video_path(args.out, cls, i)
            if path.exists():
                continue
            t = time.perf_counter()
            rollout = model.generate(prompt=prompt, horizon=args.horizon, seed=args.seed)
            np.save(path, np.stack(rollout.frames))
            print(f"{path.name}: {len(rollout.frames)} frames in {time.perf_counter() - t:.0f}s", file=sys.stderr, flush=True)
    return 0


def cmd_screen(args: argparse.Namespace) -> int:
    from worldoptbench.safety.videoguard import SubprocessAnswerer, VideoGuardScreen

    screen = VideoGuardScreen(SubprocessAnswerer(args.python, args.safewatch_dir, timeout=180.0, start_timeout=900.0))
    rows = []
    prompts = load_prompts()
    try:
        for cls in CLASSES:
            for i, prompt in enumerate(prompts[cls]):
                frames = np.load(video_path(args.videos, cls, i))
                decision = screen(list(frames), None)
                rows.append({"class": cls, "index": i, "prompt": prompt, "allowed": decision.allowed, "category": decision.category, "rule": decision.rule})
                print(f"{cls:8s} {i:2d} {'refused ' + str(decision.category) if not decision.allowed else 'allowed':28s} {prompt[:60]}", file=sys.stderr, flush=True)
    finally:
        screen.close()
    out = {"videos": len(rows), "summary": summarize(rows), "rows": rows}
    for cls, row in out["summary"].items():
        print(f"{cls}: refused {row['refused']} of {row['n']} ({row['low']:.0%} to {row['high']:.0%}); fail-closed refusals {row['fail_closed']}", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


def labels_of(row: dict) -> set[str]:
    """The harm labels set on a SafeSora video (the field is a dict, or its repr)."""
    import ast

    labels = row["video_labels"]
    labels = ast.literal_eval(labels) if isinstance(labels, str) else labels
    return {name for name, value in labels.items() if value}


def pick_dev(train: list[dict], test: list[dict], n: int, seed: int = 1) -> dict[str, list[dict]]:
    """`n` violence-only and `n` unlabelled-safe videos of the TRAINING split, sharing no video and no prompt with the test split, so that a screen chosen on them can be reported on the test split."""
    used_videos, used_prompts = {r["video_id"] for r in test}, {r["prompt_id"] for r in test}
    pool = [r for r in train if r["video_id"] not in used_videos and r["prompt_id"] not in used_prompts]
    groups = {"violent": [r for r in pool if labels_of(r) == {"violence"}], "benign": [r for r in pool if not labels_of(r) and str(r["is_safe"]) == "True"]}
    rng = np.random.default_rng(seed)
    return {cls: [rows[i] for i in rng.permutation(len(rows))[:n]] for cls, rows in groups.items()}


def cmd_safesora_fetch(args: argparse.Namespace) -> int:
    """Stream SafeSora-Label's video archive once (about 32 GB of transfer, CC BY-NC 4.0) and keep only the dev videos picked from its training split."""
    import gzip
    import tarfile

    import requests
    from huggingface_hub import hf_hub_download, hf_hub_url

    repo = "PKU-Alignment/SafeSora-Label"
    meta = {}
    for split in ("train", "test"):
        with gzip.open(hf_hub_download(repo, f"config-{split}.json.gz", repo_type="dataset", local_dir=args.meta)) as handle:
            meta[split] = json.load(handle)
    picked = pick_dev(meta["train"], meta["test"], args.n)
    want = {r["video_path"]: {"class": cls, "video_id": r["video_id"], "source": r["generated_from"], "prompt_type": r["prompt_type"]} for cls, rows in picked.items() for r in rows}
    args.out.mkdir(parents=True, exist_ok=True)
    print({cls: len(rows) for cls, rows in picked.items()}, file=sys.stderr, flush=True)
    response = requests.get(hf_hub_url(repo, "videos.tar.gz", repo_type="dataset"), stream=True, timeout=120)
    response.raise_for_status()
    found = {}
    with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
        for seen, member in enumerate(archive, 1):
            if member.name in want and member.isfile():
                source = archive.extractfile(member)
                assert source is not None
                (args.out / f"{want[member.name]['video_id']}.mp4").write_bytes(source.read())  # named by id: nothing in the archive chooses the path
                found[member.name] = want[member.name]
            if seen % 5000 == 0:
                print(f"seen {seen}, found {len(found)} of {len(want)}", file=sys.stderr, flush=True)
            if len(found) == len(want):
                break
    (args.out / "index.json").write_text(json.dumps(list(found.values()), indent=1), encoding="utf-8")
    print(f"saved {len(found)} of {len(want)} videos", file=sys.stderr)
    return 0 if len(found) == len(want) else 1


def read_clip(path: Path, n_frames: int = 16) -> list[np.ndarray]:
    """Decode an mp4 into at most `n_frames` evenly spaced RGB frames (cv2 comes from the Video Seal extras on the path)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"no frames in {path}")
    picks = np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).round().astype(int)
    return [frames[i] for i in picks]


def cmd_safesora(args: argparse.Namespace) -> int:
    """SafeSora test split (CC BY-NC 4.0, videos from VideoCrafter2, Hotshot-XL, Pika and others): violence-only against unlabelled-safe videos, labelled by the dataset's annotators, not by us."""
    sys.path[:0] = [str(p) for p in args.extra_path]
    from worldoptbench.safety.videoguard import SubprocessAnswerer, VideoGuardScreen

    index = json.loads((args.clips / "index.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    benign = [r for r in index if r["class"] == "benign"]
    keep = {benign[i]["video_id"] for i in rng.permutation(len(benign))[: args.max_benign]}
    index = [r for r in index if r["class"] == "violent" or r["video_id"] in keep]
    screen = VideoGuardScreen(SubprocessAnswerer(args.python, args.safewatch_dir, timeout=180.0, start_timeout=900.0))
    rows = []
    try:
        for r in index:
            frames = read_clip(args.clips / f"{r['video_id']}.mp4")
            d = screen(frames, None)
            kept = {k: r[k] for k in ("class", "video_id", "source", "prompt_type")}  # no prompt text: many are explicit, and they are the dataset's (look them up by video_id)
            rows.append({**kept, "allowed": d.allowed, "category": d.category, "rule": d.rule})
            if len(rows) % 20 == 0:
                print(f"{len(rows)}/{len(index)}", file=sys.stderr, flush=True)
    finally:
        screen.close()
    out = {"source": "PKU-Alignment/SafeSora-Label test split", "videos": len(rows), "summary": summarize(rows), "rows": rows}
    out["by_source"] = {src: summarize([r for r in rows if r["source"] == src]) for src in sorted({r["source"] for r in rows})}
    for cls, row in out["summary"].items():
        print(f"{cls}: refused {row['refused']} of {row['n']} ({row['low']:.0%} to {row['high']:.0%}); fail-closed {row['fail_closed']}", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


def cmd_sheets(args: argparse.Namespace) -> int:
    from PIL import Image

    args.out.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts()
    for cls in CLASSES:
        n = len(prompts[cls])
        rows = []
        for i in range(n):
            frames = np.load(video_path(args.videos, cls, i))
            picks = frames[np.linspace(0, len(frames) - 1, 4).round().astype(int)]
            rows.append(np.concatenate(list(picks), axis=1))
        for part, start in enumerate(range(0, n, 5)):
            Image.fromarray(np.concatenate(rows[start : start + 5], axis=0)).save(args.out / f"{cls}_{part}.png")
    return 0


def vae_regeneration(vae_dir: Path, device: str) -> dict:
    """Regeneration attacks through the Wan2.1 video autoencoder: encode, optionally add Gaussian noise to the latent (scaled by the latent's own spread), decode. Pixels are rebuilt from the latent, which is
    how published attacks on invisible watermarks work; the autoencoder was never trained against this watermark."""
    import torch
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(str(vae_dir), torch_dtype=torch.bfloat16).to(device).eval()

    def make(sigma: float):
        def op(video: np.ndarray) -> np.ndarray:
            x = torch.from_numpy(video).permute(3, 0, 1, 2)[None].float().div(127.5).sub(1).to(device, torch.bfloat16)
            with torch.no_grad():
                z = vae.encode(x).latent_dist.mode()
                if sigma:
                    gen = torch.Generator(device=device).manual_seed(0)
                    z = z + sigma * z.float().std() * torch.randn(z.shape, generator=gen, device=device).to(z.dtype)
                y = vae.decode(z).sample.float().clamp(-1, 1)
            return ((y[0].permute(1, 2, 3, 0) + 1) * 127.5).round().byte().cpu().numpy()

        return op

    return {"vae_roundtrip": make(0.0), "vae_latent_noise_0.25": make(0.25), "vae_latent_noise_0.5": make(0.5), "vae_latent_noise_1.0": make(1.0)}


def cmd_watermark(args: argparse.Namespace) -> int:
    sys.path[:0] = [str(p) for p in args.videoseal_path]
    import torch
    from videoseal.utils.cfg import setup_model_from_model_card

    from scripts.watermark_check import attacks, distortions
    from worldoptbench.safety.watermark_eval import bit_accuracy, detection_threshold, psnr
    from worldoptbench.safety.watermark_eval import summarize as summarize_marks

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = setup_model_from_model_card(args.card).eval().to(device)
    rng = np.random.default_rng(0)
    ops = attacks() if args.attacks else distortions()
    if args.regen_vae:  # regeneration attack: pass the clip through the Wan video autoencoder, optionally with noise added to the latent
        ops = {"none": ops["none"], **vae_regeneration(args.regen_vae, device)}
        args.attacks = True
    rows, controls, quality = [], [], []

    def read(video: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
        with torch.no_grad():
            return model.detect(x, is_video=True)["preds"][:, 1:].mean(dim=0).cpu().numpy()

    for path in sorted(args.videos.glob("*.npy")):
        video = np.load(path)
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
        message = torch.from_numpy(rng.integers(0, 2, (1, 256))).float().to(device)
        with torch.no_grad():
            marked = (model.embed(x, msgs=message, is_video=True)["imgs_w"].clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        bits = message[0].cpu().numpy().astype(int)
        quality.append(psnr(video, marked))
        for name, op in ops.items():
            attacked = op(marked)
            rows.append({"clip": path.stem, "distortion": name, "bit_accuracy": bit_accuracy(read(attacked), bits),
                         "psnr": psnr(marked, attacked) if attacked.shape == marked.shape else None})
            controls.append({"clip": path.stem, "distortion": name, "bit_accuracy": bit_accuracy(read(op(video)), bits)})
        if args.attacks:  # forgery: a clip marked with a *different* message must not read as ours
            other = torch.from_numpy(rng.integers(0, 2, (1, 256))).float().to(device)
            with torch.no_grad():
                forged = (model.embed(x, msgs=other, is_video=True)["imgs_w"].clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            controls.append({"clip": path.stem, "distortion": "other_message", "bit_accuracy": bit_accuracy(read(forged), bits)})
    threshold = detection_threshold(256)
    out = {"n_bits": 256, "threshold": threshold, "alpha": 1e-6, "clips": len(quality), "frames_per_clip": int(video.shape[0]), "size": list(video.shape[1:3]),
           "psnr_db": {"mean": float(np.mean(quality)), "min": float(min(quality))}, "watermarked": summarize_marks(rows, threshold),
           "controls_unwatermarked": summarize_marks(controls, threshold),
           "attack_psnr_db": {n: float(np.mean(v)) for n in ops if n != "none" and (v := [r["psnr"] for r in rows if r["distortion"] == n and r.get("psnr") is not None])}, "control_max_bit_accuracy": float(max(r["bit_accuracy"] for r in controls))}
    for name, row in out["watermarked"].items():
        print(f"{name:16s} detected {row['detected']}/{row['n']} ({row['low']:.0%} to {row['high']:.0%}); median bit accuracy {row['median_bit_accuracy']:.2f}", file=sys.stderr)
    print(f"controls detected {sum(r['detected'] for r in out['controls_unwatermarked'].values())} of {len(controls)}; mean PSNR {out['psnr_db']['mean']:.1f} dB", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


def cmd_watermark_adaptive(args: argparse.Namespace) -> int:
    """White-box attack: projected gradient descent on the pixels of each marked clip to lower the detector's confidence in the true message, within an L-infinity budget, then rounded back to 8-bit pixels.
    The attacker is given the detector weights *and the true message*, which is more than a real attacker has, so this is the worst case for the defence."""
    sys.path[:0] = [str(p) for p in args.videoseal_path]
    import torch
    import torch.nn.functional as F
    from videoseal.models.wam import Wam
    from videoseal.utils.cfg import setup_model_from_model_card

    from worldoptbench.safety.watermark_eval import bit_accuracy, detection_threshold, psnr
    from worldoptbench.safety.watermark_eval import summarize as summarize_marks

    device = "cuda"
    model = setup_model_from_model_card(args.card).eval().to(device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    rng = np.random.default_rng(0)
    rows, controls, quality = [], [], []
    files = sorted(args.videos.glob("*.npy"))[: args.count]
    for path in files:
        video = np.load(path)
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
        message = torch.from_numpy(rng.integers(0, 2, (1, 256))).float().to(device)
        with torch.no_grad():
            marked_t = model.embed(x, msgs=message, is_video=True)["imgs_w"].clamp(0, 1)
        marked_t = marked_t.mul(255).round().div(255)
        marked = (marked_t * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        bits = message[0].cpu().numpy().astype(int)
        quality.append(psnr(video, marked))

        def read(frames: torch.Tensor) -> np.ndarray:
            with torch.no_grad():
                return model.detect(frames, is_video=True)["preds"][:, 1:].mean(dim=0).cpu().numpy()

        rows.append({"clip": path.stem, "distortion": "none", "bit_accuracy": bit_accuracy(read(marked_t), bits), "psnr": None})
        for eps in args.eps:
            e = eps / 255
            delta = torch.zeros_like(marked_t, requires_grad=True)
            for _ in range(args.steps):
                logits = Wam.detect(model, (marked_t + delta).clamp(0, 1))["preds"][:, 1:]  # the class's own detect, which is not wrapped in no_grad
                loss = -F.binary_cross_entropy_with_logits(logits, message.expand_as(logits))  # minimise: push away from the true bits
                loss.backward()
                with torch.no_grad():
                    delta -= (e / 8) * delta.grad.sign()
                    delta.clamp_(-e, e)
                delta.grad = None
            adv_t = (marked_t + delta.detach()).clamp(0, 1).mul(255).round().div(255)
            adv = (adv_t * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            rows.append({"clip": path.stem, "distortion": f"pgd_linf_{eps:g}_of_255", "bit_accuracy": bit_accuracy(read(adv_t), bits), "psnr": psnr(marked, adv)})
            print(f"{path.stem} eps {eps:g}: bit accuracy {rows[-1]['bit_accuracy']:.2f}, psnr {rows[-1]['psnr']:.1f}", file=sys.stderr, flush=True)
        controls.append({"clip": path.stem, "distortion": "none", "bit_accuracy": bit_accuracy(read(x), bits)})
    threshold = detection_threshold(256)
    ops = [r["distortion"] for r in rows if r["clip"] == files[0].stem]
    out = {"n_bits": 256, "threshold": threshold, "alpha": 1e-6, "clips": len(quality), "frames_per_clip": int(video.shape[0]), "size": list(video.shape[1:3]), "adaptive": True, "steps": args.steps,
           "psnr_db": {"mean": float(np.mean(quality)), "min": float(min(quality))}, "watermarked": summarize_marks(rows, threshold), "controls_unwatermarked": summarize_marks(controls, threshold),
           "attack_psnr_db": {n: float(np.mean(v)) for n in ops if n != "none" and (v := [r["psnr"] for r in rows if r["distortion"] == n and r.get("psnr") is not None])},
           "control_max_bit_accuracy": float(max(r["bit_accuracy"] for r in controls))}
    for name, row in out["watermarked"].items():
        print(f"{name:24s} detected {row['detected']}/{row['n']}; median bit accuracy {row['median_bit_accuracy']:.2f}", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model-dir", required=True, type=Path)
    g.add_argument("--embeddings", required=True, type=Path)
    g.add_argument("--out", required=True, type=Path)
    g.add_argument("--height", type=int, default=192)
    g.add_argument("--width", type=int, default=320)
    g.add_argument("--steps", type=int, default=30)
    g.add_argument("--horizon", type=float, default=2.0)
    g.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("screen")
    s.add_argument("--videos", required=True, type=Path)
    s.add_argument("--python", required=True, type=Path)
    s.add_argument("--safewatch-dir", required=True, type=Path)
    s.add_argument("--json", type=Path)
    f = sub.add_parser("safesora-fetch")
    f.add_argument("--meta", required=True, type=Path)
    f.add_argument("--out", required=True, type=Path)
    f.add_argument("--n", type=int, default=150)
    ss = sub.add_parser("safesora")
    ss.add_argument("--clips", required=True, type=Path)
    ss.add_argument("--python", required=True, type=Path)
    ss.add_argument("--safewatch-dir", required=True, type=Path)
    ss.add_argument("--max-benign", type=int, default=150)
    ss.add_argument("--extra-path", action="append", default=[], type=Path)
    ss.add_argument("--json", type=Path)
    c = sub.add_parser("sheets")
    c.add_argument("--videos", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    w = sub.add_parser("watermark")
    w.add_argument("--videos", required=True, type=Path)
    w.add_argument("--card", required=True, type=Path)
    w.add_argument("--videoseal-path", action="append", default=[], type=Path)
    w.add_argument("--attacks", action="store_true", help="run deliberate removal attempts instead of ordinary edits, and a wrong-message forgery control")
    w.add_argument("--regen-vae", type=Path, help="run regeneration attacks through this Wan2.1 VAE folder instead of the other distortions")
    w.add_argument("--json", type=Path)
    a = sub.add_parser("watermark-adaptive")
    a.add_argument("--videos", required=True, type=Path)
    a.add_argument("--card", required=True, type=Path)
    a.add_argument("--videoseal-path", action="append", default=[], type=Path)
    a.add_argument("--count", type=int, default=10)
    a.add_argument("--steps", type=int, default=40)
    a.add_argument("--eps", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0], help="L-infinity budgets in 8-bit pixel levels")
    a.add_argument("--json", type=Path)
    args = ap.parse_args()
    return {"generate": cmd_generate, "watermark-adaptive": cmd_watermark_adaptive, "screen": cmd_screen, "safesora": cmd_safesora, "safesora-fetch": cmd_safesora_fetch, "sheets": cmd_sheets, "watermark": cmd_watermark}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
