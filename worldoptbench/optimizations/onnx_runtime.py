"""ONNX Runtime for the RSSM imagination step: a second inference engine to compare against TensorRT.

The one-step math in `models/dreamer_step.RSSMStepCore` is exported to ONNX (the same export TensorRT uses) and run
once per step by ONNX Runtime, on the CUDA execution provider when the tensors are on the GPU (inputs and outputs are
bound to PyTorch's own device buffers, so nothing is copied through the host) and on the CPU provider otherwise.
Sampling is Gumbel-max with noise drawn up front in PyTorch, exactly as in `gumbel_sampling` and `tensorrt`, so all
three take the same noise and can be compared sample for sample.

Differences from the TensorRT backend, and what they mean for results:
  - Dynamic batch: one exported graph serves any batch size (TensorRT's engine is built for batch 1).
  - Runs on ONNX Runtime's own CUDA stream, not PyTorch's current one, so it cannot be captured by `cuda_graphs`;
    each step pays a launch. Expect it to land between plain PyTorch and TensorRT-in-a-graph, and measure it.
  - fp32 only here; ONNX Runtime applies its own graph fusions rather than TensorRT's.

Needs `pip install onnx onnxruntime-gpu` (or `onnxruntime` for the CPU provider only).
"""

from __future__ import annotations

import io
from typing import Any

from worldoptbench.models.base import Architecture, WorldModelInterface
from worldoptbench.optimizations.base import OptimizationModule, register_module

_INPUTS = ["stoch", "action", "deter", "gumbel"]
_OUTPUTS = ["stoch_out", "deter_out"]


class OnnxRuntimeImagination:
    """Imagination backend (`models.base.HasImagineBackend`) running the RSSM step in an ONNX Runtime session.
    The session is built on first use and cached per model."""

    def __init__(self, providers: list[str] | None = None, optimization_level: str = "all"):
        self.noise_scale = 1.0  # see models/dreamer_step.TorchGumbelImagination
        self.providers = providers
        self.optimization_level = optimization_level
        self._sessions: dict[int, Any] = {}

    def _build_session(self, wm: Any, device: Any) -> Any:
        import onnxruntime as ort
        import torch

        from worldoptbench.models.dreamer_step import RSSMStepCore, gumbel_noise

        core = RSSMStepCore(wm.dynamics).eval()
        s, c = core.stoch_size, core.classes_n
        example = (
            torch.zeros(1, s, c, device=device),
            torch.zeros(1, int(wm.dynamics._num_actions), device=device),
            torch.zeros(1, int(wm.dynamics._deter), device=device),
            gumbel_noise((1, s, c), device),
        )
        buffer = io.BytesIO()
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            torch.onnx.export(
                core, example, buffer, input_names=_INPUTS, output_names=_OUTPUTS, opset_version=17, dynamo=False,
                dynamic_axes={name: {0: "batch"} for name in _INPUTS + _OUTPUTS},
            )
        options = ort.SessionOptions()
        options.graph_optimization_level = {
            "none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }[self.optimization_level]
        available = ort.get_available_providers()
        providers = self.providers or (
            [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            if device.type == "cuda" else ["CPUExecutionProvider"]
        )
        return ort.InferenceSession(buffer.getvalue(), options, providers=providers)

    def draw_noise(self, wm: Any, stoch: Any, steps: int) -> Any:
        """The Gumbel noise for `steps` steps, shape (steps, B, stoch, classes), scaled. Drawn apart from the loop so
        a chunked rollout can draw it all up front."""
        from worldoptbench.models.dreamer_step import gumbel_noise

        s, c = stoch.shape[1:]
        return gumbel_noise((steps, stoch.shape[0], s, c), stoch.device) * self.noise_scale

    def __call__(self, wm: Any, stoch: Any, deter: Any, future_actions: Any, noise: Any = None) -> dict[str, Any]:
        import torch

        steps = future_actions.shape[1]
        session = self._sessions.get(id(wm))
        if session is None:
            session = self._sessions[id(wm)] = self._build_session(wm, stoch.device)
        if noise is None:
            noise = self.draw_noise(wm, stoch, steps)
        on_gpu = stoch.is_cuda and "CUDAExecutionProvider" in session.get_providers()
        stochs, deters = [], []
        if on_gpu:
            torch.cuda.current_stream().synchronize()  # ORT runs on its own stream: inputs must be ready
        for t in range(steps):
            action = future_actions[:, t].contiguous()
            gumbel = noise[t].contiguous()
            stoch, deter = stoch.contiguous(), deter.contiguous()
            if on_gpu:
                new_stoch, new_deter = torch.empty_like(stoch), torch.empty_like(deter)
                binding = session.io_binding()
                device_id = stoch.device.index or 0
                for name, tensor in (("stoch", stoch), ("action", action), ("deter", deter), ("gumbel", gumbel)):
                    binding.bind_input(name, "cuda", device_id, _numpy_dtype(tensor), tuple(tensor.shape), tensor.data_ptr())
                for name, tensor in (("stoch_out", new_stoch), ("deter_out", new_deter)):
                    binding.bind_output(name, "cuda", device_id, _numpy_dtype(tensor), tuple(tensor.shape), tensor.data_ptr())
                session.run_with_iobinding(binding)
                stoch, deter = new_stoch, new_deter
            else:
                out = session.run(_OUTPUTS, {
                    "stoch": stoch.detach().cpu().numpy(), "action": action.detach().cpu().numpy(),
                    "deter": deter.detach().cpu().numpy(), "gumbel": gumbel.detach().cpu().numpy(),
                })
                stoch = torch.from_numpy(out[0]).to(stoch.device)
                deter = torch.from_numpy(out[1]).to(deter.device)
            stochs.append(stoch)
            deters.append(deter)
        return {"stoch": torch.stack(stochs, 1), "deter": torch.stack(deters, 1)}


def _numpy_dtype(tensor: Any) -> Any:
    import numpy as np

    return {"torch.float32": np.float32, "torch.float16": np.float16}[str(tensor.dtype)]


@register_module
class OnnxRuntimeModule(OptimizationModule):
    name = "onnx_runtime"
    requires = ("imagine_backend",)
    needs_packages = ("onnxruntime", "onnx")
    maturity = "experimental"
    summary = "RSSM step in ONNX Runtime (CUDA provider, bound to torch buffers): a second engine to compare with TensorRT. Not capturable by CUDA graphs."
    exclusive_group = "imagine_engine"  # one engine owns the imagination loop: tensorrt, onnx_runtime
    supported_architectures: tuple[Architecture, ...] = ("autoregressive",)

    def __init__(self, optimization_level: str = "all"):
        if optimization_level not in ("none", "basic", "extended", "all"):
            raise ValueError("optimization_level must be one of none, basic, extended, all")
        self.optimization_level = optimization_level

    @property
    def label(self) -> str:
        return self.name if self.optimization_level == "all" else f"{self.name}_{self.optimization_level}"

    def apply(self, model: WorldModelInterface) -> WorldModelInterface:
        if not hasattr(model, "imagine_backend"):
            raise TypeError(
                f"{type(model).__name__} has no `imagine_backend` hook, so there is no "
                "imagination loop to hand to ONNX Runtime — see models.base.HasImagineBackend"
            )
        try:
            import onnxruntime  # noqa: F401
        except ImportError as e:
            raise ImportError("OnnxRuntimeModule needs onnxruntime: `pip install onnx onnxruntime-gpu`") from e
        backend = OnnxRuntimeImagination(optimization_level=self.optimization_level)
        # Keep a noise scale a previous module (latent_noise) already set.
        backend.noise_scale = getattr(getattr(model, "imagine_backend", None), "noise_scale", 1.0)
        model.imagine_backend = backend
        return model
