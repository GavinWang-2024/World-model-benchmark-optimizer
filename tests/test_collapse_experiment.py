import numpy as np
import pytest

torch = pytest.importorskip("torch")  # CI installs no torch

from scripts.collapse_experiment import CLIP, clips, sharpness


def test_clips_pair_each_frame_with_the_action_that_leads_to_it():
    frames = np.arange(2 * 20 * 4, dtype=np.uint8).reshape(2, 20, 2, 2)[..., None].repeat(3, axis=-1)
    actions = np.arange(2 * 20 * 6, dtype=np.float32).reshape(2, 20, 6)
    xs, acts = clips(frames, actions, stride=5)
    assert xs.shape[1] == CLIP and acts.shape[1] == CLIP - 1
    assert (acts[0, 0] == actions[0, 1]).all()  # the action after frame 0 sits at index 1


def test_blurring_lowers_the_sharpness_measure():
    torch.manual_seed(0)
    sharp = torch.rand(4, 3, 64, 64)
    blurred = torch.nn.functional.avg_pool2d(sharp, 5, 1, 2)
    assert sharpness(blurred) < 0.3 * sharpness(sharp)
