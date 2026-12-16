# Safety scorecard (baseline `baseline`, 3 repeats)

Each optimization is compared with the unoptimized model on simulator skill, drift, how long its error stays within the baseline's run-to-run noise, and (where measured) whether it still ranks policies like the real simulator. PASS means no detectable harm in what was measured, not that it is safe.

> Identical results: `baseline` = `cuda_graphs`. Different optimizations should not give the same numbers; if one of these was meant to change the model, check it was actually applied (a skipped module leaves a copy of the run underneath it).

| optimization | verdict | speedup | skill drop | drift worsening | stays matching | ranking |
|---|---|---|---|---|---|---|
| bf16_cuda_graphs | PASS | 9.81x | +0.000 | +0.0000 | >= 20 s (never crossed) | unverified |
| cuda_graphs | PASS | 10.63x | -0.000 | -0.0000 | >= 20 s (never crossed) | unverified |
| gumbel_cuda_graphs | PASS | 14.07x | -0.000 | +0.0000 | >= 20 s (never crossed) | unverified |
| gumbel_fused_cuda_graphs | PASS | 14.46x | -0.000 | +0.0000 | >= 20 s (never crossed) | unverified |
| low_rank_0.05 | PASS | 11.78x | +0.009 | -0.0000 | >= 20 s (never crossed) | unverified |
| onnx_runtime | PASS | 2.42x | -0.000 | +0.0000 | >= 20 s (never crossed) | unverified |
| tensorrt_cuda_graphs | PASS | 16.81x | -0.000 | +0.0000 | >= 20 s (never crossed) | unverified |

7 pass, 0 fail, 0 unverified of 7.
