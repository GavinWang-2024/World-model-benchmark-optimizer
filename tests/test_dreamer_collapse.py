import numpy as np
import pytest

pytest.importorskip("torch")

from scripts.dreamer_collapse import BLOCK, KEEP, laplacian_sharpness, synthesize


def _episode(n=120):
    rng = np.random.default_rng(0)
    return {"image": rng.integers(0, 255, (n, 8, 8, 3), dtype=np.uint8), "action": rng.random((n, 2)).astype(np.float32), "reward": np.zeros(n, np.float32)}


def test_synthesize_keeps_context_frames_and_replaces_the_rest_of_each_block():
    ep = _episode()
    out = synthesize(ep, lambda ctx, prev, fut: np.zeros((len(ctx), BLOCK - KEEP, 8, 8, 3), np.uint8))
    for s in (0, BLOCK):
        assert (out["image"][s : s + KEEP] == ep["image"][s : s + KEEP]).all()
        assert (out["image"][s + KEEP : s + BLOCK] == 0).all()
    assert (out["image"][2 * BLOCK :] == ep["image"][2 * BLOCK :]).all()  # the partial last block stays real
    assert (out["action"] == ep["action"]).all() and ep["image"].max() > 0  # the input is not modified


def test_laplacian_sharpness_drops_when_blurred():
    import torch

    x = torch.rand(3, 4, 16, 16, 3)
    blurred = torch.nn.functional.avg_pool2d(x.reshape(-1, 16, 16, 3).permute(0, 3, 1, 2), 3, 1, 1).permute(0, 2, 3, 1).reshape(3, 4, 16, 16, 3)
    assert (laplacian_sharpness(blurred) < laplacian_sharpness(x)).all()
