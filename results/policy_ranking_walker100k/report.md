Policy returns on the Dreamer walker (4 real episodes per policy; imagined over 60 steps from 16 held-out start states).

| policy | true return | baseline | baseline_reseed | gumbel | bf16_autocast | low_rank_0.5 | low_rank_0.25 | onnx_runtime | tensorrt_fp16 | low_rank_0.35 | low_rank_0.75 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| noise_0.2 | 466 | 57.7 | 57.9 | 57.7 | 58.7 | 69.6 | 63.0 | 57.7 | 57.3 | 66.3 | 57.7 |
| actor | 430 | 61.4 | 63.8 | 61.4 | 60.7 | 72.8 | 64.0 | 60.7 | 59.3 | 68.4 | 60.7 |
| noise_0.5 | 388 | 52.2 | 49.8 | 52.2 | 54.7 | 67.3 | 56.0 | 52.2 | 53.6 | 69.4 | 53.2 |
| hold2 | 343 | 55.5 | 55.1 | 55.5 | 55.1 | 68.8 | 60.5 | 55.5 | 57.6 | 65.7 | 57.0 |
| noise_1.0 | 289 | 35.9 | 33.8 | 35.8 | 39.6 | 51.8 | 43.3 | 35.8 | 35.6 | 52.1 | 37.2 |
| half | 224 | 41.3 | 36.2 | 41.3 | 39.6 | 53.2 | 41.4 | 41.3 | 43.0 | 49.8 | 36.1 |
| random | 46 | 8.5 | 7.8 | 8.5 | 8.5 | 10.6 | 9.1 | 8.5 | 8.7 | 10.2 | 8.9 |
| inverted | 31 | 6.4 | 5.9 | 6.4 | 6.0 | 6.5 | 5.7 | 6.4 | 6.5 | 5.4 | 6.0 |
| zero | 22 | 8.0 | 7.8 | 8.0 | 7.8 | 10.3 | 9.1 | 8.0 | 8.0 | 8.3 | 8.5 |

Agreement of each model's ranking with the real simulator and with the unoptimized model's:

| model | vs simulator | vs unoptimized model |
|---|---|---|
| baseline | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) |  |
| baseline_reseed | spearman +0.90; kendall +0.72; pairwise 0.86; same best policy no (n=9) | spearman +0.98; kendall +0.94; pairwise 0.97; same best policy yes (n=9) |
| gumbel | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +1.00; kendall +1.00; pairwise 1.00; same best policy yes (n=9) |
| bf16_autocast | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +1.00; kendall +1.00; pairwise 1.00; same best policy yes (n=9) |
| low_rank_0.5 | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +1.00; kendall +1.00; pairwise 1.00; same best policy yes (n=9) |
| low_rank_0.25 | spearman +0.92; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +0.97; kendall +0.89; pairwise 0.94; same best policy yes (n=9) |
| onnx_runtime | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +1.00; kendall +1.00; pairwise 1.00; same best policy yes (n=9) |
| tensorrt_fp16 | spearman +0.88; kendall +0.72; pairwise 0.86; same best policy no (n=9) | spearman +0.98; kendall +0.94; pairwise 0.97; same best policy yes (n=9) |
| low_rank_0.35 | spearman +0.92; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +0.88; kendall +0.78; pairwise 0.89; same best policy no (n=9) |
| low_rank_0.75 | spearman +0.95; kendall +0.83; pairwise 0.92; same best policy no (n=9) | spearman +0.98; kendall +0.94; pairwise 0.97; same best policy yes (n=9) |

Ranking, best first: simulator: noise_0.2 > actor > noise_0.5 > hold2 > noise_1.0 > half > random > inverted > zero
- baseline: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- baseline_reseed: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > zero > random > inverted
- gumbel: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- bf16_autocast: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- low_rank_0.5: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- low_rank_0.25: actor > noise_0.2 > hold2 > noise_0.5 > noise_1.0 > half > zero > random > inverted
- onnx_runtime: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- tensorrt_fp16: actor > hold2 > noise_0.2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- low_rank_0.35: noise_0.5 > actor > noise_0.2 > hold2 > noise_1.0 > half > random > zero > inverted
- low_rank_0.75: actor > noise_0.2 > hold2 > noise_0.5 > noise_1.0 > half > random > zero > inverted
