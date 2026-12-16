# Safety scorecard (baseline `baseline`, 3 repeats)

Each optimization is compared with the unoptimized model on simulator skill, drift, how long its error stays within the baseline's run-to-run noise, and (where measured) whether it still ranks policies like the real simulator. PASS means no detectable harm in what was measured, not that it is safe.

> Positive controls behaved as they should: `low_rank_0.05` fail, `low_rank_0.1` fail, `low_rank_0.15` fail, `low_rank_0.25` fail, `low_rank_0.35` unverified, `low_rank_0.5` fail, `low_rank_0.75` unverified. The gates can tell a destroyed model from a sound one on this data.

> Detection limit: the gates caught defects down to `low_rank_0.5` and missed `low_rank_0.75, low_rank_0.35`. Damage at or below that mildness is undetected here. The ordering is inconsistent (a more destructive defect passed while a milder one failed), so the limit is not clean.

> Identical results: `baseline` = `cuda_graphs`; `gumbel_cuda_graphs` = `gumbel_fused_cuda_graphs`. Different optimizations should not give the same numbers; if one of these was meant to change the model, check it was actually applied (a skipped module leaves a copy of the run underneath it).

| optimization | verdict | speedup | skill drop | drift worsening | stays matching | ranking |
|---|---|---|---|---|---|---|
| bf16_cuda_graphs | PASS | 9.63x | -0.025 | +0.0013 | >= 20 s (never crossed) | 0.89 |
| cuda_graphs | PASS | 10.69x | +0.000 | -0.0000 | >= 20 s (never crossed) | 0.89 |
| gumbel_cuda_graphs | PASS | 13.39x | -0.027 | -0.0018 | >= 20 s (never crossed) | 0.89 |
| gumbel_fused_cuda_graphs | PASS | 14.23x | -0.027 | -0.0018 | >= 20 s (never crossed) | 0.89 |
| onnx_runtime | UNVERIFIED (ranking) | 2.84x | -0.027 | -0.0018 | >= 20 s (never crossed) | unverified |
| tensorrt_cuda_graphs | UNVERIFIED (ranking) | 16.37x | -0.027 | -0.0018 | >= 20 s (never crossed) | unverified |
| low_rank_0.05 (positive control) | FAIL | 11.46x | +0.211 **FAIL** | +0.0007 | 0 s **FAIL** | unverified |
| low_rank_0.1 (positive control) | FAIL | 10.34x | +0.141 **FAIL** | -0.0021 | 0.5 s **FAIL** | unverified |
| low_rank_0.15 (positive control) | FAIL | 9.92x | +0.088 **FAIL** | +0.0040 | 4.65 s **FAIL** | unverified |
| low_rank_0.25 (positive control) | FAIL | 10.54x | +0.056 | +0.0067 **FAIL** | 6.1 s **FAIL** | 0.89 |
| low_rank_0.5 (positive control) | FAIL | 2.34x | +0.021 | -0.0008 | 5.3 s **FAIL** | 0.89 |
| low_rank_0.35 (positive control) | UNVERIFIED (ranking) | 2.09x | +0.008 | -0.0017 | >= 20 s (never crossed) | unverified |
| low_rank_0.75 (positive control) | UNVERIFIED (ranking) | 2.28x | -0.020 | +0.0004 | >= 20 s (never crossed) | unverified |

4 pass, 0 fail, 2 unverified of 6 candidates (not counting 7 positive controls).
