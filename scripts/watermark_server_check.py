"""Runs the server's watermarker (the real Video Seal worker) on real clips and reads the message back: unedited, after H.264, and on the same clips unwatermarked.

    python scripts/watermark_server_check.py --python <env python> --card <card.yaml> --videoseal-path <dir> --videos "<dir of .avi>" --count 8

This checks the *wiring* (frames in, frames out, the key-derived message, detection against it); the robustness measurements are in `scripts/watermark_check.py`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.safewatch_false_flags import decode_video
from scripts.watermark_check import h264
from worldoptbench.safety.watermark import VideoSealWatermarker
from worldoptbench.safety.watermark_eval import detection_threshold, psnr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", required=True, type=Path)
    ap.add_argument("--card", required=True, type=Path)
    ap.add_argument("--videoseal-path", action="append", default=[], type=Path)
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--count", type=int, default=8)
    args = ap.parse_args()
    marker = VideoSealWatermarker(args.python, args.card, b"a-secret-for-this-check", videoseal_paths=args.videoseal_path)
    wrong_key = VideoSealWatermarker(args.python, args.card, b"a-different-secret", videoseal_paths=args.videoseal_path)
    threshold = detection_threshold(256)
    rows = []
    try:
        for path in sorted(args.videos.glob("*.avi"))[: args.count]:
            video = decode_video(path)[:32]
            marked = np.stack(marker(list(video), None))
            rows.append({
                "clip": path.stem, "psnr": psnr(video, marked),
                "unedited": marker.detect(list(marked)), "h264_crf23": marker.detect(list(h264(marked, 23))),
                "unwatermarked": marker.detect(list(video)), "marked_read_with_other_key": wrong_key.detect(list(marked)),
            })
            r = rows[-1]
            print(f"{r['clip']:16s} psnr {r['psnr']:.1f} dB | unedited {r['unedited']:.2f} | h264 {r['h264_crf23']:.2f} | unwatermarked {r['unwatermarked']:.2f} | other key {r['marked_read_with_other_key']:.2f}", file=sys.stderr, flush=True)
    finally:
        marker.close()
        wrong_key.close()
    ok = all(r["unedited"] >= threshold and r["unwatermarked"] < threshold and r["marked_read_with_other_key"] < threshold for r in rows)
    print(f"threshold {threshold:.3f}; every wiring expectation held: {ok}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
