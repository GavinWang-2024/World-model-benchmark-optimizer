"""The fused Triton sampling kernel must return the same samples as the PyTorch computation it replaces."""

import pytest

torch = pytest.importorskip("torch")  # the kernel tests need PyTorch; CI without it skips them

from worldoptbench.kernels import available, fused_sample, reference_sample
from worldoptbench.models.dreamer_step import gumbel_noise

needs_gpu = pytest.mark.skipif(not available(), reason="needs Triton and a CUDA device")


def _inputs(batch, stoch=32, classes=32, dtype=torch.float32, seed=0, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = (torch.randn(batch, stoch, classes, device=device, generator=gen) * 3).to(dtype)
    torch.manual_seed(seed)
    return logits, gumbel_noise((batch, stoch, classes), device).to(dtype)


def test_reference_is_a_valid_one_hot_on_cpu():
    logits, noise = _inputs(4, device="cpu")
    out = reference_sample(logits, noise, 0.01)
    assert out.shape == logits.shape and torch.all(out.sum(-1) == 1)


def test_fused_falls_back_to_the_reference_without_cuda():
    logits, noise = _inputs(4, device="cpu")
    assert torch.equal(fused_sample(logits, noise, 0.01), reference_sample(logits, noise, 0.01))


@needs_gpu
@pytest.mark.parametrize("batch", [1, 3, 16, 129])
def test_fused_matches_reference_in_float32(batch):
    logits, noise = _inputs(batch)
    assert torch.equal(fused_sample(logits, noise, 0.01), reference_sample(logits, noise, 0.01))


@needs_gpu
@pytest.mark.parametrize("classes", [5, 16, 32, 48])
def test_fused_handles_class_counts_that_are_not_powers_of_two(classes):
    logits, noise = _inputs(8, classes=classes)
    out = fused_sample(logits, noise, 0.01)
    assert torch.equal(out, reference_sample(logits, noise, 0.01)) and torch.all(out.sum(-1) == 1)


@needs_gpu
def test_fused_is_a_sample_from_the_distribution():
    logits = torch.tensor([[2.0, 0.0, -1.0]], device="cuda").expand(20000, 3).contiguous()
    torch.manual_seed(1)
    out = fused_sample(logits, gumbel_noise(tuple(logits.shape), "cuda"), 0.0)
    expected = torch.softmax(logits[0], -1)
    assert torch.allclose(out.mean(0), expected, atol=0.02)


@needs_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_inputs_still_give_valid_samples_that_mostly_agree(dtype):
    logits, noise = _inputs(64, dtype=dtype)
    out, ref = fused_sample(logits, noise, 0.01), reference_sample(logits, noise, 0.01)
    assert out.dtype == dtype and torch.all(out.float().sum(-1) == 1)
    assert (out == ref).all(-1).float().mean() > 0.95  # float32 inside the kernel; near-ties can differ


@needs_gpu
def test_a_noise_shape_mismatch_is_rejected():
    logits, noise = _inputs(2)
    with pytest.raises(ValueError, match="gumbel noise shape"):
        fused_sample(logits, noise[:1], 0.01)
