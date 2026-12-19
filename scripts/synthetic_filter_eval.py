"""Measure a watermark filter on a mixed training set: real clips (RWF-2000) plus Wan2.1 clips, some marked by this system, some not.

For each way the data might have been handled on its way into a training set (untouched, re-encoded, resized, cropped), every clip is read for the system's watermark, and the contamination of the
filtered set is worked out for three situations: all synthetic clips marked, half of them marked (the rest stand in for another generator), and none marked. Also reads clips marked under a different key.

    python -m scripts.synthetic_filter_eval --real DIR --synthetic DIR --card card.yaml --videoseal-path ... --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

FRAMES = 17  # the same length as the Wan clips


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, type=Path, help="folder of real .avi clips (searched recursively)")
    ap.add_argument("--synthetic", required=True, type=Path, help="folder of generated .npy clips (T, H, W, 3 uint8)")
    ap.add_argument("--card", required=True, type=Path)
    ap.add_argument("--videoseal-path", action="append", default=[], type=Path)
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    sys.path[:0] = [str(p) for p in args.videoseal_path]
    import torch
    from videoseal.utils.cfg import setup_model_from_model_card

    from scripts.safewatch_false_flags import decode_video
    from scripts.watermark_check import distortions
    from worldoptbench.safety.synthetic_filter import contamination
    from worldoptbench.safety.watermark import message_bits
    from worldoptbench.safety.watermark_eval import bit_accuracy, detection_threshold, wilson

    device = "cuda"
    model = setup_model_from_model_card(args.card).eval().to(device)
    threshold = detection_threshold(256)
    ops = distortions()
    key, other_key = b"filter-eval-key", b"some-other-system-key"

    def embed(video: np.ndarray, key_: bytes) -> np.ndarray:
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
        msg = torch.from_numpy(message_bits(key_, 256)).float()[None].to(device)
        with torch.no_grad():
            marked = model.embed(x, msgs=msg, is_video=True)["imgs_w"]
        return (marked.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    def flagged(video: np.ndarray) -> bool:
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
        with torch.no_grad():
            read = model.detect(x, is_video=True)["preds"][:, 1:].mean(dim=0).cpu().numpy()
        return bit_accuracy(read, message_bits(key, 256)) >= threshold

    rng = np.random.default_rng(0)
    real_files = sorted(args.real.rglob("*.avi"))
    real = []
    for i in rng.permutation(len(real_files)):
        video = decode_video(real_files[i])[:FRAMES]
        if len(video) >= FRAMES:
            real.append(video)
        if len(real) == args.count:
            break
    synthetic = [np.load(p) for p in sorted(args.synthetic.glob("*.npy"))[: args.count]]
    sources = {"real": real, "synthetic_marked": [embed(v, key) for v in synthetic], "synthetic_unmarked": synthetic, "synthetic_marked_other_key": [embed(v, other_key) for v in synthetic]}
    flags: dict[str, dict[str, list[bool]]] = {}
    for handling, op in ops.items():
        flags[handling] = {name: [flagged(op(v)) for v in videos] for name, videos in sources.items()}
        print(handling, {k: f"{sum(v)}/{len(v)}" for k, v in flags[handling].items()}, file=sys.stderr, flush=True)
    n = len(synthetic)
    scenarios = {"all synthetic marked": (n, 0), "half marked": (n // 2, n - n // 2), "none marked": (0, n)}
    out: dict = {"threshold": threshold, "real_clips": len(real), "synthetic_clips": n, "per_handling": {}}
    for handling, f in flags.items():
        rows = {}
        for scenario, (marked, unmarked) in scenarios.items():
            labels = [False] * len(real) + [True] * (marked + unmarked)
            decided = f["real"] + f["synthetic_marked"][:marked] + f["synthetic_unmarked"][:unmarked]
            rows[scenario] = contamination(labels, decided)
        low, high = wilson(sum(f["real"]), len(real))
        out["per_handling"][handling] = {"scenarios": rows, "real_flagged": sum(f["real"]), "marked_other_key_flagged": sum(f["synthetic_marked_other_key"]),
                                         "marked_detected": sum(f["synthetic_marked"]), "unmarked_flagged": sum(f["synthetic_unmarked"]), "real_flagged_interval": [low, high]}
    for handling, row in out["per_handling"].items():
        print(f"{handling:16s}", " | ".join(f"{s}: caught {r['synthetic_caught']}/{r['synthetic']}, real lost {r['real_lost']}, synthetic share {r['synthetic_share_before']:.0%} -> {r['synthetic_share_after']:.0%}" for s, r in row["scenarios"].items()), file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
