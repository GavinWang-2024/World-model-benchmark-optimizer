import pytest

torch = pytest.importorskip("torch")

from scripts.collapse_experiment import Predictor
from scripts.state_corruption_experiment import CORRUPT_AFTER, per_step_mse, run, swap_corruption


def _setup():
    torch.manual_seed(0)
    model = Predictor(act_dim=2).eval()
    x = torch.rand(6, 9, 3, 64, 64)
    a = torch.rand(6, 8, 2)
    return model, x, a


def test_a_clean_run_matches_the_models_own_rollout_and_has_no_alarms_without_thresholds():
    model, x, a = _setup()
    pred, alarms = run(model, x, a, None, None)
    assert torch.allclose(pred, model.rollout(x[:, 0], a), atol=1e-5)
    assert not alarms.any()


def test_corruption_changes_only_the_steps_after_the_corruption_point():
    model, x, a = _setup()
    clean, _ = run(model, x, a, None, None)
    bad, _ = run(model, x, a, lambda z: z + 5.0, None)
    assert torch.allclose(clean[:, : CORRUPT_AFTER + 1], bad[:, : CORRUPT_AFTER + 1])
    assert not torch.allclose(clean[:, CORRUPT_AFTER + 1 :], bad[:, CORRUPT_AFTER + 1 :])


def test_the_shield_alarms_on_a_huge_error_and_reanchors_the_state():
    model, x, a = _setup()
    thresholds = torch.full((8,), 1e-9)  # any error alarms
    pred, alarms = run(model, x, a, None, thresholds)
    assert alarms.all()
    # after re-anchoring on the real frame at step t, step t+1 starts from the encoding of x[:, t+1]
    z = model.enc(x[:, 1])
    z = z + model.dyn(torch.cat([z, a[:, 1]], dim=1))
    assert torch.allclose(pred[:, 1], model.dec(z), atol=1e-5)


def test_swap_corruption_gives_each_clip_its_neighbours_state_and_mse_shape():
    z = torch.arange(12.0).view(4, 3)
    assert torch.equal(swap_corruption(z)[1], z[0])
    assert per_step_mse(torch.zeros(4, 8, 3, 2, 2), torch.ones(4, 8, 3, 2, 2)).shape == (4, 8)
