"""The worker that runs Video Seal: `python -m worldoptbench.safety.watermark_worker <model card.yaml>`.

Started by `VideoSealWatermarker` in an environment that has Video Seal. Prints `@@{"ready": true}` after loading, then answers one JSON request per line on stdin:
  {"op": "embed", "path": "<.npy of (T, H, W, 3) uint8>", "bits": [0/1 x 256]}  ->  @@{"out": "<.npy of the watermarked frames, same shape>"}
  {"op": "detect", "path": "<.npy>"}                                           ->  @@{"bits": [detector output per bit, positive = 1]}
or `@@{"error": "..."}`; exits on `{"quit": true}` or end of input. Only `@@` lines are protocol. The checkpoint is loaded with `weights_only=True` by Video Seal's own loader (its code was read:
no network or subprocess use in the loading path, other than an optional download that a local checkpoint path avoids).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write("@@" + json.dumps(message) + "\n")
    sys.stdout.flush()


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m worldoptbench.safety.watermark_worker <model card.yaml>", file=sys.stderr)
        return 2
    try:
        import torch
        from videoseal.utils.cfg import setup_model_from_model_card

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = setup_model_from_model_card(Path(argv[0])).eval().to(device)
    except Exception as error:  # noqa: BLE001
        _send({"error": f"could not load the model: {type(error).__name__}: {error}"})
        return 1
    _send({"ready": True})
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("quit"):
            break
        try:
            video = np.load(request["path"])
            x = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).to(device)
            with torch.no_grad():
                if request["op"] == "embed":
                    msg = torch.tensor([request["bits"]], dtype=torch.float32, device=device)
                    marked = model.embed(x, msgs=msg, is_video=True)["imgs_w"]
                    out = (marked.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as handle:
                        np.save(handle, out)
                    _send({"out": handle.name})
                elif request["op"] == "detect":
                    preds = model.detect(x, is_video=True)["preds"]
                    _send({"bits": [float(v) for v in preds[:, 1:].mean(dim=0).cpu().numpy()]})
                else:
                    _send({"error": f"unknown op {request['op']!r}"})
        except Exception as error:  # noqa: BLE001
            _send({"error": f"{type(error).__name__}: {error}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
