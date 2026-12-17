"""A pixel watermark on every generated video, through Video Seal in a worker process.

`VideoSealWatermarker` has the shape the server expects of `watermarker=`: called with the generated frames, it returns the same frames with a 256-bit message embedded. The message is not random per
video: it is derived from a secret key (HMAC-SHA256), so the same server always embeds the same message, and `detect()` can tell whether a video carries *this server's* message from the bit accuracy
alone (a video that does not carry it agrees on about half the bits by chance; `watermark_eval.detection_threshold` gives the level at which that stops being plausible). Someone without the key
cannot tell which bits are expected, but anyone with the Video Seal detector can see that *a* watermark is present; the key only controls which message is the server's.

Video Seal needs its own dependencies (see SAFETY.md), so it runs in a worker process in its own environment, like the output screen. **It fails closed**: if the worker cannot start, times out, or returns
something unusable, `WatermarkError` is raised, and the server refuses the response instead of releasing frames it was meant to mark.

Measured limits (SAFETY.md): it survives resizing, cropping, blur, brightness and light H.264, is lost under stronger compression, and was not tested against deliberate removal or on generated video.
"""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path
from typing import Any

import numpy as np

from worldoptbench.safety.videoguard import SubprocessAnswerer
from worldoptbench.safety.watermark_eval import bit_accuracy

N_BITS = 256


class WatermarkError(RuntimeError):
    """The watermark could not be embedded or read, so the frames must not be released as marked."""


def message_bits(key: bytes, n_bits: int = N_BITS) -> np.ndarray:
    """The server's message: `n_bits` bits taken from HMAC-SHA256 of a fixed label under the key (expanded by counter when more than 256 are asked for)."""
    if not key:
        raise ValueError("a watermark key is required")
    blocks: list[bytes] = []
    counter = 0
    while len(blocks) * 256 < n_bits:
        blocks.append(hmac.new(key, f"worldoptbench-watermark-{counter}".encode(), hashlib.sha256).digest())
        counter += 1
    bits = np.unpackbits(np.frombuffer(b"".join(blocks), dtype=np.uint8))[:n_bits]
    return bits.astype(int)


class VideoSealWatermarker(SubprocessAnswerer):
    """Embeds, and checks for, this server's message with Video Seal in a worker process. `python` is the interpreter of an environment that has Video Seal; `card` its model card with a local checkpoint
    (see `scripts/watermark_check.py`); `videoseal_paths` are directories to add to the worker's import path; `command` replaces the worker command (for tests)."""

    def __init__(self, python: str | Path, card: str | Path, key: bytes, *, videoseal_paths: list[str | Path] | None = None, timeout: float = 180.0,
                 start_timeout: float = 600.0, command: list[str] | None = None):
        worker = [str(python), "-m", "worldoptbench.safety.watermark_worker", str(card)]
        super().__init__(python, card, timeout=timeout, start_timeout=start_timeout, command=command if command is not None else worker)
        self.extra_pythonpath = [str(p) for p in (videoseal_paths or [])]
        self.bits = message_bits(key)

    def _frames(self, frames: Any) -> np.ndarray:
        try:
            array = np.stack([np.asarray(f) for f in frames])
        except ValueError as error:
            raise WatermarkError(f"frames could not be stacked: {error}") from error
        if array.ndim != 4 or array.shape[3] != 3 or array.dtype != np.uint8 or len(array) == 0:
            raise WatermarkError(f"expected uint8 colour frames of shape (T, H, W, 3), got {array.dtype} {array.shape}")
        return array

    def __call__(self, frames: Any, request: Any = None) -> list[np.ndarray]:  # type: ignore[override]
        """The frames with the message embedded, as a list of uint8 arrays; raises WatermarkError on any failure."""
        array = self._frames(frames)
        try:
            answer = self.exchange(array, op="embed", bits=[int(b) for b in self.bits])
            out_path = Path(str(answer["out"]))
            try:
                marked = np.load(out_path)
            finally:
                out_path.unlink(missing_ok=True)
        except Exception as error:
            raise WatermarkError(f"{type(error).__name__}: {error}") from error
        if marked.shape != array.shape or marked.dtype != np.uint8:
            raise WatermarkError(f"the worker returned {marked.dtype} {marked.shape} for {array.dtype} {array.shape}")
        return list(marked)

    def detect(self, frames: Any) -> float:
        """Bit accuracy of the message read from these frames against this server's message (about 0.5 for a video that does not carry it)."""
        array = self._frames(frames)
        try:
            read = self.exchange(array, op="detect")["bits"]
        except Exception as error:
            raise WatermarkError(f"{type(error).__name__}: {error}") from error
        return bit_accuracy(read, self.bits)
