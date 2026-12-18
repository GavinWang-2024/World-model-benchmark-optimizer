"""The worker that runs the video guard model: `python -m worldoptbench.safety.videoguard_worker <model dir>`.

Meant to be started by `SubprocessAnswerer` in an environment with the guard's own dependencies (torch, an older `transformers` such as 4.46, bitsandbytes, timm, einops, sentencepiece, pillow). It loads
SafeWatch-8B in 4-bit, prints `@@{"ready": true}`, then answers one JSON request per line on stdin (`{"path": "<.npy of (8, H, W, 3) uint8 frames>"}`) with `@@{"response": "<the guard's text>"}` or
`@@{"error": "<reason>"}`, and exits on `{"quit": true}` or end of input. Only `@@` lines are protocol; everything else the libraries print is ignored by the parent.

The model's bundled Python (`trust_remote_code`) is run: read it first. For the SafeWatch-8B download it was read (no network, subprocess, exec or pickle); a different checkpoint needs the same check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from worldoptbench.safety.videoguard import PROMPT, to_pixels


def load_model(model_dir: str | Path) -> tuple[Any, Any]:
    """(model, tokenizer), the model in 4-bit so that it fits in 12 GB."""
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        model_dir, trust_remote_code=True, low_cpu_mem_usage=True, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"),
        device_map={"": 0},
    ).eval()
    return model, tokenizer


def answer_frames(model: Any, tokenizer: Any, frames: np.ndarray, max_new_tokens: int = 256, prompt: str = PROMPT) -> str:
    """The guard's raw answer for (n, H, W, 3) uint8 frames: one 448 x 448 tile each, the authors' prompt, greedy decoding."""
    import torch

    pixels = to_pixels(frames).to("cuda", torch.float16)
    question = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(pixels))) + prompt
    with torch.no_grad():
        response = model.chat(tokenizer, pixels, question, {"max_new_tokens": max_new_tokens, "do_sample": False}, num_patches_list=[1] * len(pixels))
    return str(response[0] if isinstance(response, tuple) else response)


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write("@@" + json.dumps(message) + "\n")
    sys.stdout.flush()


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m worldoptbench.safety.videoguard_worker <model dir>", file=sys.stderr)
        return 2
    try:
        model, tokenizer = load_model(argv[0])
    except Exception as error:  # noqa: BLE001
        _send({"error": f"could not load the model: {type(error).__name__}: {error}"})
        return 1
    _send({"ready": True})
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("quit"):
            break
        try:
            _send({"response": answer_frames(model, tokenizer, np.load(request["path"]), prompt=request.get("prompt") or PROMPT)})
        except Exception as error:  # noqa: BLE001
            _send({"error": f"{type(error).__name__}: {error}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
