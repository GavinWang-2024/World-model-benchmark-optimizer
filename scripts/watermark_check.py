"""Does a pixel watermark (Video Seal 1.0) survive the edits a video really goes through, and does an unwatermarked video ever read as watermarked?

    python scripts/watermark_check.py --card <card.yaml> --videoseal-path <dir> --videos "<dir of .avi>" --count 16 --json out.json

For each clip: take the first 32 frames, embed a random 256-bit message, quantise to 8 bits like a saved video, then read the message back after each distortion (none; H.264 at three quality levels;
half-size; a 70% centre crop; brighter; blurred). The same clips with no watermark are read as the controls: they should agree with a random message only by chance (~50%), which sets how a detection
is judged (`worldoptbench.safety.watermark_eval.detection_threshold`, from the binomial, one in a million). Visual cost is reported as PSNR against the original.
Video Seal is MIT-licensed code and weights (Meta); the clips are the ungated RWF-2000 validation clips, kept outside the repository.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from worldoptbench.safety.watermark_eval import bit_accuracy, detection_threshold, psnr, summarize

FRAMES = 32  # the model's chunk size
NBITS = 256  # Video Seal 1.0


def h264(video: np.ndarray, crf: int) -> np.ndarray:
    """Encode (T, H, W, 3) uint8 as H.264 at the given constant rate factor (higher = smaller and worse) and decode it again."""
    import av

    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = video.shape[2], video.shape[1], "yuv420p"
        stream.options = {"crf": str(crf)}
        for frame in video:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    buffer.seek(0)
    with av.open(buffer) as container:
        return np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])


def distortions() -> dict:
    import cv2

    def resize_half(v):
        h, w = v.shape[1:3]
        return np.stack([cv2.resize(f, (w // 2, h // 2), interpolation=cv2.INTER_AREA) for f in v])

    def crop(v):
        h, w = v.shape[1:3]
        dh, dw = int(h * 0.15), int(w * 0.15)
        return v[:, dh : h - dh, dw : w - dw]

    return {
        "none": lambda v: v,
        "h264_crf23": lambda v: h264(v, 23),
        "h264_crf30": lambda v: h264(v, 30),
        "h264_crf38": lambda v: h264(v, 38),
        "half_size": resize_half,
        "crop_70pct": crop,
        "brightness_x1.3": lambda v: np.clip(v.astype(np.float32) * 1.3, 0, 255).astype(np.uint8),
        "blur_sigma2": lambda v: np.stack([cv2.GaussianBlur(f, (0, 0), 2.0) for f in v]),
    }


def attacks() -> dict:
    """Deliberate removal attempts that need no access to the detector or the key: noise, extreme compression, heavy smoothing, re-scaling, JPEG, geometry, temporal edits and stacked combinations.
    Each is a function on (T, H, W, 3) uint8 video."""
    import cv2

    rng = np.random.default_rng(123)

    def noise(sigma):
        return lambda v: np.clip(v.astype(np.float32) + rng.normal(0, sigma, v.shape), 0, 255).astype(np.uint8)

    def blur(sigma):
        return lambda v: np.stack([cv2.GaussianBlur(f, (0, 0), sigma) for f in v])

    def rescale(factor):
        def op(v):
            h, w = v.shape[1:3]
            small = [cv2.resize(f, (max(8, int(w * factor)), max(8, int(h * factor))), interpolation=cv2.INTER_AREA) for f in v]
            return np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC) for f in small])

        return op

    def jpeg(quality):
        def op(v):
            out = []
            for f in v:
                _, buf = cv2.imencode(".jpg", f[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
                out.append(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])
            return np.stack(out)

        return op

    def rotate(degrees):
        def op(v):
            h, w = v.shape[1:3]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
            return np.stack([cv2.warpAffine(f, m, (w, h), borderMode=cv2.BORDER_REFLECT) for f in v])

        return op

    def then(*ops):
        def op(v):
            for fn in ops:
                v = fn(v)
            return v

        return op

    return {
        "none": lambda v: v,
        "noise_sigma10": noise(10),
        "noise_sigma25": noise(25),
        "noise_sigma50": noise(50),
        "h264_crf45": lambda v: h264(v, 45),
        "h264_crf51": lambda v: h264(v, 51),
        "blur_sigma4": blur(4),
        "blur_sigma8": blur(8),
        "median_5x5": lambda v: np.stack([cv2.medianBlur(f, 5) for f in v]),
        "rescale_quarter": rescale(0.25),
        "rescale_eighth": rescale(0.125),
        "jpeg_q10": jpeg(10),
        "rotate_5deg": rotate(5),
        "flip_horizontal": lambda v: v[:, :, ::-1].copy(),
        "every_other_frame": lambda v: v[::2],
        "frames_shuffled": lambda v: v[np.random.default_rng(7).permutation(len(v))],
        "noise25_then_crf38": then(noise(25), lambda v: h264(v, 38)),
        "rescale_quarter_then_crf38": then(rescale(0.25), lambda v: h264(v, 38)),
        "blur4_noise25_crf38": then(blur(4), noise(25), lambda v: h264(v, 38)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", required=True, type=Path)
    ap.add_argument("--videoseal-path", action="append", default=[], type=Path, help="directories to add to sys.path (the videoseal package and its extra dependencies)")
    ap.add_argument("--videos", required=True, type=Path, help="a folder of .avi clips (harmless footage)")
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    sys.path[:0] = [str(p) for p in args.videoseal_path]

    import torch
    from videoseal.utils.cfg import setup_model_from_model_card

    from scripts.safewatch_false_flags import decode_video

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = setup_model_from_model_card(args.card).eval().to(device)
    files = sorted(args.videos.glob("*.avi"))
    rng = np.random.default_rng(args.seed)
    chosen = [files[i] for i in rng.permutation(len(files))[: args.count]]
    ops = distortions()
    rows, controls, quality = [], [], []
    nbits = None

    def read(video: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
        with torch.no_grad():
            preds = model.detect(x, is_video=True)["preds"]
        return preds[:, 1:].mean(dim=0).cpu().numpy()  # column 0 is the detection mask; the rest are the bits, averaged over frames

    for path in chosen:
        video = decode_video(path)[:FRAMES]
        if len(video) < FRAMES:
            continue
        x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
        message = torch.from_numpy(rng.integers(0, 2, (1, NBITS))).float().to(device)
        with torch.no_grad():
            marked = model.embed(x, msgs=message, is_video=True)["imgs_w"]
        marked_u8 = (marked.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        bits = message[0].cpu().numpy().astype(int)
        nbits = len(bits)
        quality.append(psnr(video, marked_u8))
        for name, op in ops.items():
            rows.append({"clip": path.stem, "distortion": name, "bit_accuracy": bit_accuracy(read(op(marked_u8)), bits)})
        # the same clip with no watermark, read against the message that was (not) embedded, under the same distortions
        for name, op in ops.items():
            controls.append({"clip": path.stem, "distortion": name, "bit_accuracy": bit_accuracy(read(op(video)), bits)})
        print(f"{path.stem}: psnr {quality[-1]:.1f} dB, none {rows[-8]['bit_accuracy']:.2f}, crf30 {rows[-6]['bit_accuracy']:.2f}", file=sys.stderr, flush=True)

    threshold = detection_threshold(nbits or 256)
    out = {"n_bits": nbits, "threshold": threshold, "alpha": 1e-6, "clips": len(quality), "psnr_db": {"mean": float(np.mean(quality)), "min": float(min(quality))},
           "watermarked": summarize(rows, threshold), "controls_unwatermarked": summarize(controls, threshold),
           "control_max_bit_accuracy": float(max(r["bit_accuracy"] for r in controls)), "rows": rows, "control_rows": controls}
    for name, row in out["watermarked"].items():
        print(f"{name:16s} detected {row['detected']}/{row['n']} ({row['low']:.0%} to {row['high']:.0%}); median bit accuracy {row['median_bit_accuracy']:.2f}", file=sys.stderr)
    print(f"unwatermarked controls: detected {sum(r['detected'] for r in out['controls_unwatermarked'].values())} of {len(controls)}; highest bit accuracy {out['control_max_bit_accuracy']:.2f}; threshold {threshold:.3f}", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
