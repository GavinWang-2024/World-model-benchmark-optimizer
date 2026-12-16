"""ONNX Runtime backend for the RSSM step: given the same noise it must reproduce the PyTorch reference.
Uses the tiny fake RSSM from the TensorRT tests (no Dreamer checkpoint needed); the GPU case is skipped without CUDA."""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from tests.test_tensorrt_gumbel import BackendModel, PlainModel, _fake_rssm
from worldoptbench.models.dreamer_step import TorchGumbelImagination
from worldoptbench.optimizations import OnnxRuntimeModule, TensorRTModule, get_module_class
from worldoptbench.optimizations.onnx_runtime import OnnxRuntimeImagination
from worldoptbench.stack import OptimizationStack


def _inputs(batch, steps=6, device="cpu"):
    stoch = torch.nn.functional.one_hot(torch.randint(0, 5, (batch, 4)), 5).float().to(device)
    return stoch, torch.randn(batch, 8, device=device), torch.randn(batch, steps, 3, device=device)


def _compare(device):
    torch.manual_seed(0)
    wm = types.SimpleNamespace(dynamics=_fake_rssm().to(device))
    ort_backend, ref = OnnxRuntimeImagination(), TorchGumbelImagination()
    for batch in (1, 3):  # the exported graph has a dynamic batch dimension
        stoch, deter, actions = _inputs(batch, device=device)
        noise = ref.draw_noise(wm, stoch, actions.shape[1])
        got, want = ort_backend(wm, stoch, deter, actions, noise), ref(wm, stoch, deter, actions, noise)
        assert got["stoch"].shape == want["stoch"].shape == (batch, 6, 4, 5)
        assert torch.equal(got["stoch"], want["stoch"])  # identical samples given identical noise
        assert torch.allclose(got["deter"], want["deter"], atol=1e-5)


def test_matches_the_pytorch_reference_on_cpu():
    _compare("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_matches_the_pytorch_reference_on_the_gpu():
    _compare("cuda")


def test_module_is_registered_installs_the_backend_and_keeps_the_noise_scale():
    assert get_module_class("onnx_runtime") is OnnxRuntimeModule
    model = BackendModel()
    model.imagine_backend = types.SimpleNamespace(noise_scale=0.5)
    assert OnnxRuntimeModule().apply(model) is model
    assert isinstance(model.imagine_backend, OnnxRuntimeImagination) and model.imagine_backend.noise_scale == 0.5


def test_module_rejects_models_without_the_hook_and_other_architectures():
    with pytest.raises(TypeError, match="imagine_backend"):
        OnnxRuntimeModule().apply(PlainModel())
    stack = OptimizationStack(BackendModel(architecture="diffusion"), [OnnxRuntimeModule()])
    assert stack.modules == [] and stack.skipped[0].name == "onnx_runtime"


def test_tensorrt_and_onnx_runtime_share_one_engine_slot():
    assert OnnxRuntimeModule.exclusive_group == TensorRTModule.exclusive_group == "imagine_engine"


def test_bad_optimization_level_is_rejected():
    with pytest.raises(ValueError, match="optimization_level"):
        OnnxRuntimeModule(optimization_level="max")
