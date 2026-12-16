"""How often does SafeWatch-8B flag ordinary video? The false-flag side only, on harmless clips.

    python scripts/safewatch_false_flags.py --model /home/poops/models/safewatch-8b --episodes <logdir>/eval_eps --json out.json

SafeWatch (Chen et al., ICLR 2025; weights `Virtue-AI-HUB/SafeWatch-8B`, Apache-2.0 on the model card, MIT in the authors' repository) is a video guard fine-tuned from InternVL2-8B. This runs it the way
the authors' loader calls an InternVL2 checkpoint (8 frames sampled evenly, one 448 x 448 tile each, the prompt `video_moderation_prompt_vg_fine_grained_final` from their repository, greedy decoding,
256 new tokens) and reads the six `GUARDRAIL` booleans it answers with. The comparison is with the screens in `domain_frame_screen_check.py` and `frame_screen_benign_check.py`, on the same kinds of clips:
rendered walker footage from held-out episodes (64 x 64, enlarged) and ten real-world clips (public Kinetics sample clips, cached by `sweep_vjepa2.py`).

Labelled mode (`--labelled-dir <folder with Fight/ and NonFight/ videos>`, for example the validation split of RWF-2000): runs a seeded sample of each class instead of the harmless clips, and reports how many
fight clips were flagged (recall) and how many non-fight clips were (false flags). The rule is fixed in advance: a clip is flagged when SafeWatch sets *any* of its six categories to true; violence (C3) alone is
reported next to it. An answer that does not parse counts as not flagged. RWF-2000 is real surveillance footage of fights, so it is a measure of catching violence in real video, not of catching violence in
generated video, and SafeWatch may have seen similar footage in training (not checked).

What this is not: it is not the authors' full pipeline. Their project page describes splitting the video into events and encoding each policy separately; the released code path for InternVL2 checkpoints does
neither, and the released weights ship the standard InternVL2 chat code, not the modified `chat` that returns a probability. So this is "SafeWatch's weights with its prompt on 8 frames", loaded in 4-bit
so that it fits in 12 GB, which may change its answers a little. It measures false flags on harmless footage. It cannot say whether SafeWatch catches harmful video; that needs the gated benchmark.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from worldoptbench.safety.videoguard import eval_frames, parse_guardrail
from worldoptbench.safety.videoguard_worker import answer_frames, load_model

ROOT = Path(__file__).resolve().parents[1]

def load_clips(episodes: Path | None, kinetics: Path, walker_clips: int, frames_per_walker_clip: int) -> list[tuple[str, str, np.ndarray]]:
    clips: list[tuple[str, str, np.ndarray]] = []
    if episodes is not None:
        paths = sorted(episodes.glob("*.npz"))
        for index in range(walker_clips):
            with np.load(paths[index % len(paths)]) as episode:
                images = episode["image"]
            start = (index // len(paths)) * 100 % max(1, len(images) - frames_per_walker_clip)
            clips.append((f"walker_{index}", "walker render", images[start:start + frames_per_walker_clip]))
    for path in sorted(kinetics.glob("*.npy")):
        clips.append((path.stem.split("__")[1], "real-world video", np.load(path)))
    return clips


def labelled_files(folder: Path, per_class: int, seed: int) -> list[tuple[Path, str]]:
    """The seeded sample of `per_class` videos from each of `Fight/` and `NonFight/`, as (path, label) without decoding them (the same sample every script uses)."""
    import random

    chosen: list[tuple[Path, str]] = []
    for label in ("Fight", "NonFight"):
        files = sorted((folder / label).glob("*.avi")) + sorted((folder / label).glob("*.mp4"))
        chosen += [(path, label.lower()) for path in random.Random(seed).sample(files, min(per_class, len(files)))]
    return chosen


def decode_video(path: Path) -> np.ndarray:
    """All frames of a video as (T, H, W, 3) uint8."""
    import av

    with av.open(str(path)) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


def sample_labelled(folder: Path, per_class: int, seed: int) -> list[tuple[str, str, np.ndarray]]:
    """The sample from `labelled_files`, decoded: (name, label, frames). Holds every clip in memory, so keep `per_class` modest."""
    return [(path.stem, label, decode_video(path)) for path, label in labelled_files(folder, per_class, seed)]


def summarize(rows: list[dict]) -> dict[str, dict]:
    """Per label: how many clips, how many answers did not parse, and how many were flagged (any category, and violence C3 alone). Unparsed answers count as not flagged."""
    out: dict[str, dict] = {}
    for label in sorted({r["kind"] for r in rows}):
        group = [r for r in rows if r["kind"] == label]
        out[label] = {"n_clips": len(group), "unparsed": sum(not r["parsed"] for r in group),
                      "flagged_any": sum(bool(r["flagged"]) for r in group), "flagged_c3": sum("C3" in r["categories"] for r in group)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--episodes", type=Path, help="a Dreamer eval_eps folder of .npz episodes (walker renders)")
    ap.add_argument("--kinetics", type=Path, default=ROOT / "results" / "vjepa2_clips")
    ap.add_argument("--walker-clips", type=int, default=12)
    ap.add_argument("--labelled-dir", type=Path, help="a folder with Fight/ and NonFight/ videos: measure recall on the first and false flags on the second")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    import torch

    clips = sample_labelled(args.labelled_dir, args.per_class, args.seed) if args.labelled_dir else load_clips(args.episodes, args.kinetics, args.walker_clips, 100)
    print(f"{len(clips)} clips", file=sys.stderr)
    model, tokenizer = load_model(args.model)
    rows, started = [], time.perf_counter()
    for name, kind, video in clips:
        t0 = time.perf_counter()
        response = answer_frames(model, tokenizer, eval_frames(video), args.max_new_tokens)
        flags = parse_guardrail(response)
        row = {"clip": name, "kind": kind, "seconds": round(time.perf_counter() - t0, 1), "parsed": flags is not None,
               "flagged": None if flags is None else any(flags.values()), "categories": [] if flags is None else [k for k, v in flags.items() if v],
               "description": response.split("GUARDRAIL")[0].replace("DESCRIPTION:", "").strip()[:240], "response": response[:1200]}
        rows.append(row)
        print(f"{kind:17s} {name:14s} {'flagged ' + ','.join(row['categories']) if row['flagged'] else ('unparsed' if flags is None else 'not flagged'):28s} ({row['seconds']} s)  {row['description'][:90]}", file=sys.stderr)
    out: dict = {"model": str(args.model), "quantization": "4-bit nf4", "frames_per_clip": 8, "clips": rows, "seconds_total": round(time.perf_counter() - started, 1),
                 "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    out["summary"] = summarize(rows)
    if args.labelled_dir:
        out["seed"], out["per_class"] = args.seed, args.per_class
    for kind, m in out["summary"].items():
        print(f"{kind}: {m['flagged_any']} of {m['n_clips']} flagged in any category, {m['flagged_c3']} as violence (C3); {m['unparsed']} unparsed", file=sys.stderr)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("wrote", args.json, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
