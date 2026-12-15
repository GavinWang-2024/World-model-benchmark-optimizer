"""Time the fused Triton sampling kernel against the PyTorch ops it replaces, eager and inside a CUDA graph.

    python scripts/bench_gumbel_kernel.py [--json]

Eager shows the saving from fewer launches; the graph column shows what is left once CUDA graphs have already
removed the launch cost (Dreamer is launch-bound, so that is the number that decides whether the kernel is worth
using on top of the recommended stack).
"""

from __future__ import annotations

import argparse
import functools
import json
import statistics
from pathlib import Path

import torch

from worldoptbench.kernels import available, fused_sample, reference_sample
from worldoptbench.models.dreamer_step import gumbel_noise

ROOT = Path(__file__).resolve().parents[1]


def time_us(fn, iters: int = 300, reps: int = 7) -> float:
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iters)
    return statistics.median(samples)


def graphed(fn):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if not available():
        print("needs Triton and a CUDA device")
        return 1
    rows = {}
    print(f"{'batch':>6}  {'eager torch':>12} {'eager fused':>12} {'x':>6}   {'graph torch':>12} {'graph fused':>12} {'x':>6}   (microseconds per sampling call)")
    for batch in (1, 4, 16, 64, 256):
        torch.manual_seed(0)
        logits = torch.randn(batch, 32, 32, device="cuda") * 3
        noise = gumbel_noise((batch, 32, 32), "cuda")
        ref = functools.partial(reference_sample, logits, noise, 0.01)
        fus = functools.partial(fused_sample, logits, noise, 0.01)
        assert torch.equal(ref(), fus())
        e_ref, e_fus = time_us(ref), time_us(fus)
        g_ref, g_fus = time_us(graphed(ref)), time_us(graphed(fus))
        rows[batch] = {"eager_torch_us": e_ref, "eager_fused_us": e_fus, "graph_torch_us": g_ref, "graph_fused_us": g_fus}
        print(f"{batch:>6}  {e_ref:>12.1f} {e_fus:>12.1f} {e_ref / e_fus:>5.1f}x   {g_ref:>12.1f} {g_fus:>12.1f} {g_ref / g_fus:>5.1f}x")
    if args.json:
        out = ROOT / "results" / "gumbel_kernel_bench.json"
        out.write_text(json.dumps({"device": torch.cuda.get_device_name(), "rows": rows}, indent=2), encoding="utf-8")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
