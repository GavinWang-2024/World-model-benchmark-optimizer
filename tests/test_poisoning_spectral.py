import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.collapse_experiment import Predictor
from scripts.poisoning_spectral import ATTACKS, clip_features, spectral_scores


def test_spectral_scores_rank_a_shifted_subgroup_first():
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(200, 16, generator=g) * 0.1
    feats[:6] += torch.linspace(1, 2, 16)  # a small group offset along one direction
    top = set(np.argsort(-spectral_scores(feats))[:6])
    assert top == set(range(6))


def test_clip_features_have_two_latents_per_clip():
    torch.manual_seed(0)
    model = Predictor(act_dim=2).eval()
    feats = clip_features(model, torch.rand(5, 9, 3, 64, 64))
    assert feats.shape == (5, 512)


def test_all_five_attacks_poison_the_requested_share():
    xs = torch.rand(20, 9, 3, 16, 16)
    assert set(ATTACKS) == {"step", "ramp", "flip", "tint", "shift"}
    for poisoner, _ in ATTACKS.values():
        bad, mask = poisoner(xs, 0.1, np.random.default_rng(0))
        assert mask.sum() == 2 and bad.shape == xs.shape
