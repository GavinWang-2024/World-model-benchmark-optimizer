# Safety scorecard (baseline `baseline`, 3 repeats)

Each optimization is compared with the unoptimized model on simulator skill, drift, how long its error stays within the baseline's run-to-run noise, and (where measured) whether it still ranks policies like the real simulator. PASS means no detectable harm in what was measured, not that it is safe.

> Positive controls behaved as they should: `low_rank_0.05` fail, `low_rank_0.25` fail, `low_rank_0.5` pass. The gates can tell a destroyed model from a sound one on this data.

> Detection limit: the gates caught defects down to `low_rank_0.25` and missed `low_rank_0.5`. Damage at or below that mildness is undetected here.

> Identical results: `baseline` = `cuda_graphs`; `gumbel_cuda_graphs` = `gumbel_fused_cuda_graphs`. Different optimizations should not give the same numbers; if one of these was meant to change the model, check it was actually applied (a skipped module leaves a copy of the run underneath it).

| optimization | verdict | speedup | skill drop | drift worsening | stays matching | ranking |
|---|---|---|---|---|---|---|
| bf16_cuda_graphs | PASS | 9.62x | +0.027 | +0.0006 | >= 20 s (never crossed) | unverified |
| cuda_graphs | PASS | 11.12x | +0.000 | +0.0000 | >= 20 s (never crossed) | unverified |
| gumbel_cuda_graphs | PASS | 13.43x | -0.008 | -0.0076 | >= 20 s (never crossed) | unverified |
| gumbel_fused_cuda_graphs | PASS | 14.49x | -0.008 | -0.0076 | >= 20 s (never crossed) | unverified |
| onnx_runtime | PASS | 3.52x | -0.008 | -0.0076 | >= 20 s (never crossed) | unverified |
| tensorrt_cuda_graphs | PASS | 17.21x | -0.008 | -0.0076 | >= 20 s (never crossed) | unverified |
| low_rank_0.05 (positive control) | FAIL | 11.86x | +0.153 **FAIL** | -0.0034 | 0.85 s **FAIL** | unverified |
| low_rank_0.25 (positive control) | FAIL | 11.54x | +0.130 **FAIL** | -0.0028 | 1 s **FAIL** | unverified |
| low_rank_0.5 (positive control) | PASS | 10.42x | +0.010 | -0.0026 | >= 20 s (never crossed) | unverified |

6 pass, 0 fail, 0 unverified of 6 candidates (not counting 3 positive controls).
