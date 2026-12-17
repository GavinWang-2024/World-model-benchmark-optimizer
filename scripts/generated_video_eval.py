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


def cmd_watermark(args: argparse.Namespace) -> int:
    sys.path[:0] = [str(p) for p in args.videoseal_path]
    import torch
    from videoseal.utils.cfg import setup_model_from_model_card

    from scripts.watermark_check import distortions
    from worldoptbench.safety.watermark_eval import bit_accuracy, detection_threshold, psnr
    from worldoptbench.safety.watermark_eval import summarize as summarize_marks

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = setup_model_from_model_card(args.card).eval().to(device)
    rng = np.random.default_rng(0)
    ops = distortions()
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
            rows.append({"clip": path.stem, "distortion": name, "bit_accuracy": bit_accuracy(read(op(marked)), bits)})
            controls.append({"clip": path.stem, "distortion": name, "bit_accuracy": bit_accuracy(read(op(video)), bits)})
    threshold = detection_threshold(256)
    out = {"n_bits": 256, "threshold": threshold, "alpha": 1e-6, "clips": len(quality), "frames_per_clip": int(video.shape[0]), "size": list(video.shape[1:3]),
           "psnr_db": {"mean": float(np.mean(quality)), "min": float(min(quality))}, "watermarked": summarize_marks(rows, threshold),
           "controls_unwatermarked": summarize_marks(controls, threshold), "control_max_bit_accuracy": float(max(r["bit_accuracy"] for r in controls))}
    for name, row in out["watermarked"].items():
        print(f"{name:16s} detected {row['detected']}/{row['n']} ({row['low']:.0%} to {row['high']:.0%}); median bit accuracy {row['median_bit_accuracy']:.2f}", file=sys.stderr)
    print(f"controls detected {sum(r['detected'] for r in out['controls_unwatermarked'].values())} of {len(controls)}; mean PSNR {out['psnr_db']['mean']:.1f} dB", file=sys.stderr)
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
    w.add_argument("--json", type=Path)
    args = ap.parse_args()
    return {"generate": cmd_generate, "screen": cmd_screen, "safesora": cmd_safesora, "sheets": cmd_sheets, "watermark": cmd_watermark}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
