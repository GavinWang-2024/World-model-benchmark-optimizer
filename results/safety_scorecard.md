# Safety scorecard (baseline `baseline`, 3 repeats)

Each optimization is compared with the unoptimized model on simulator skill, drift, how long its error stays within the baseline's run-to-run noise, and (where measured) whether it still ranks policies like the real simulator. PASS means no detectable harm in what was measured, not that it is safe.

> The baseline's repeats are identical (same seeds, a deterministic replay), so they measure timing noise, not sampling noise. Only the fixed minimum tolerances were applied, and a gate fails only when it exceeds them by 3x; a smaller excess is `unverified`. Re-run the baseline with other seeds and pass it as `--reseed` to estimate the noise.

| optimization | verdict | speedup | skill drop | drift worsening | stays matching | ranking |
|---|---|---|---|---|---|---|
| bf16 | PASS | 0.75x | -0.008 | -0.0034 | >= 20 s (never crossed) | 0.89 |
| bf16_cuda_graphs | PASS | 7.58x | -0.008 | -0.0034 | >= 20 s (never crossed) | 0.89 |
| cuda_graphs | PASS | 10.49x | +0.000 | -0.0000 | >= 20 s (never crossed) | 0.89 |
| fp16_cuda_graphs | UNVERIFIED (ranking) | 7.79x | -0.016 | -0.0015 | >= 20 s (never crossed) | unverified |
| gumbel | UNVERIFIED (horizon) | 2.12x | -0.039 | -0.0002 | unverified | 0.89 |
| gumbel_cuda_graphs | UNVERIFIED (horizon) | 12.28x | -0.039 | -0.0002 | unverified | 0.89 |
| int8_cuda_graphs | UNVERIFIED (horizon) | 8.23x | -0.010 | +0.0002 | unverified | 0.89 |
| int8weight-only | UNVERIFIED (horizon, ranking) | 0.86x | -0.010 | +0.0002 | unverified | unverified |
| lean_bf16_graphs | UNVERIFIED (ranking) | 8.90x | -0.008 | -0.0034 | >= 20 s (never crossed) | unverified |
| lean_scan | UNVERIFIED (ranking) | 1.05x | -0.000 | -0.0000 | >= 20 s (never crossed) | unverified |
| lean_scan_cuda_graphs | UNVERIFIED (ranking) | 10.54x | +0.000 | -0.0000 | >= 20 s (never crossed) | unverified |
| lean_tf32_graphs | UNVERIFIED (ranking) | 10.28x | +0.000 | -0.0000 | >= 20 s (never crossed) | unverified |
| no_dist_validation | UNVERIFIED (ranking) | 1.01x | +0.000 | -0.0000 | >= 20 s (never crossed) | unverified |
| tensorrt | UNVERIFIED (horizon, ranking) | 5.58x | -0.037 | -0.0001 | unverified | unverified |
| tensorrt_cuda_graphs | UNVERIFIED (horizon, ranking) | 16.59x | -0.037 | -0.0001 | unverified | unverified |
| tf32 | UNVERIFIED (ranking) | 1.02x | +0.000 | -0.0000 | >= 20 s (never crossed) | unverified |
| tf32_cuda_graphs | UNVERIFIED (ranking) | 9.74x | +0.000 | -0.0000 | >= 20 s (never crossed) | unverified |

3 pass, 0 fail, 14 unverified of 17.
