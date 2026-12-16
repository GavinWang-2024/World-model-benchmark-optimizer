"""A fused Triton kernel for the tail of the DreamerV3 imagination step.

After the RSSM's output layer produces logits (batch, stoch, classes), the step samples one class per row:

    probs   = softmax(logits) * (1 - unimix) + unimix / classes
    index   = argmax(log(probs) + gumbel)             # Gumbel-max: a sample from `probs`
    onehot  = (arange(classes) == index)

Eager PyTorch runs that as about seven small kernels (softmax, two scalings, log, add, argmax, compare, cast).
Dreamer is launch-bound (see DREAMER_SETUP.md): each launch costs the CPU about 11 us while the GPU finishes
the work in under one, so the cost is the number of launches, not the arithmetic. This kernel does all of it
in one launch, with the row held in registers (classes is 32 in the default model).

It takes the same pre-drawn Gumbel noise as the PyTorch path, so the two return the same samples
(checked in tests/test_gumbel_kernel.py); it does not draw its own, which keeps the chunked rollout's random
stream independent of the chunk size and keeps the TensorRT path's "noise handed in" design.

Arithmetic is done in float32 whatever the input dtype. The PyTorch path computes in the logits' own dtype, so
for bf16 or fp16 logits the two can differ on near-ties; in float32 they agree.
"""

from __future__ import annotations

from typing import Any

import torch

try:  # Triton only exists on Linux/CUDA builds of PyTorch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - depends on the platform
    HAS_TRITON = False


def reference_sample(logits: torch.Tensor, gumbel: torch.Tensor, unimix: float) -> torch.Tensor:
    """The unfused PyTorch computation (what `RSSMStepCore.forward` does), returning a one-hot like `logits`."""
    classes = logits.shape[-1]
    probs = torch.softmax(logits, -1) * (1.0 - unimix) + unimix / classes
    index = torch.argmax(torch.log(probs) + gumbel, -1, keepdim=True)
    arange = torch.arange(classes, device=logits.device).view(*([1] * (logits.dim() - 1)), classes)
    return (arange == index).to(logits.dtype)


if HAS_TRITON:

    @triton.jit
    def _gumbel_onehot_kernel(  # type: ignore[no-untyped-def]
        logit_ptr, gumbel_ptr, out_ptr, n_rows, n_cols, unimix,
        BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.arange(0, BLOCK_C)
        mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
        offs = rows[:, None] * n_cols + cols[None, :]
        x = tl.load(logit_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
        g = tl.load(gumbel_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        e = tl.exp(x - tl.max(x, axis=1)[:, None])  # padded columns are -inf, so they contribute 0
        p = e / tl.sum(e, axis=1)[:, None]
        p = p * (1.0 - unimix) + unimix / n_cols
        score = tl.where(mask, tl.log(p) + g, -float("inf"))
        best = tl.max(score, axis=1)
        # the lowest index among ties, like torch.argmax
        first = tl.min(tl.where(score == best[:, None], cols[None, :], BLOCK_C), axis=1)
        tl.store(out_ptr + offs, (cols[None, :] == first[:, None]).to(out_ptr.dtype.element_ty), mask=mask)


def fused_sample(logits: torch.Tensor, gumbel: torch.Tensor, unimix: float, *, block_rows: int = 16) -> torch.Tensor:
    """One-hot samples, same shape and dtype as `logits`, in one kernel launch. Falls back to the PyTorch
    computation when Triton or CUDA is unavailable or the classes dimension is too large for one block."""
    classes = logits.shape[-1]
    if not (HAS_TRITON and logits.is_cuda) or classes > 1024:
        return reference_sample(logits, gumbel, unimix)
    if gumbel.shape != logits.shape:
        raise ValueError(f"gumbel noise shape {tuple(gumbel.shape)} must equal logits shape {tuple(logits.shape)}")
    logits_c, gumbel_c = logits.contiguous(), gumbel.contiguous()
    rows = logits_c.numel() // classes
    out = torch.empty_like(logits_c)
    grid = (triton.cdiv(rows, block_rows),)
    _gumbel_onehot_kernel[grid](
        logits_c, gumbel_c, out, rows, classes, float(unimix),
        BLOCK_R=block_rows, BLOCK_C=triton.next_power_of_2(classes),
    )
    return out.view(logits.shape)


def available() -> bool:
    """True when the fused kernel can run here (Triton installed and a CUDA device present)."""
    return HAS_TRITON and torch.cuda.is_available()


def describe() -> dict[str, Any]:
    return {"triton": HAS_TRITON, "cuda": torch.cuda.is_available(), "kernel": "gumbel_onehot"}
