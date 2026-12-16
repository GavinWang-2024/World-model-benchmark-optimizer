Policy returns on the Dreamer walker (4 real episodes per policy; imagined over 60 steps from 16 held-out start states).

| policy | true return | baseline | baseline_reseed | gumbel | bf16_autocast | low_rank_0.5 | low_rank_0.25 |
|---|---|---|---|---|---|---|---|
| noise_0.2 | 466 | 57.7 | 57.9 | 57.7 | 58.7 | 69.6 | 63.0 |
| actor | 430 | 61.4 | 63.8 | 61.4 | 60.7 | 72.8 | 64.0 |
| noise_0.5 | 388 | 52.2 | 49.8 | 52.2 | 54.7 | 67.3 | 56.0 |
| hold2 | 343 | 55.5 | 55.1 | 55.5 | 55.1 | 68.8 | 60.5 |
| noise_1.0 | 289 | 35.9 | 33.8 | 35.8 | 39.6 | 51.8 | 43.3 |
| half | 224 | 41.3 | 36.2 | 41.3 | 39.6 | 53.2 | 41.4 |
| random | 46 | 8.5 | 7.8 | 8.5 | 8.5 | 10.6 | 9.1 |
| inverted | 31 | 6.4 | 5.9 | 6.4 | 6.0 | 6.5 | 5.7 |
| zero | 22 | 8.0 | 7.8 | 8.0 | 7.8 | 10.3 | 9.1 |

Agreement of each model's ranking with the real simulator and with the unoptimized model's:

| model | vs simulator | vs unoptimized model |
|---|---|---|
| baseline | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) |  |
| baseline_reseed | spearman +0.90; kendall +0.72; pairwise 0.86; same best policy no (n=9) | spearman +0.98; kendall +0.94; pairwise 0.97; same best policy yes (n=9) |
| gumbel | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +1.00; kendall +1.00; pairwise 1.00; same best policy yes (n=9) |
| bf16_autocast | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +1.00; kendall +1.00; pairwise 1.00; same best policy yes (n=9) |
| low_rank_0.5 | spearman +0.93; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +1.00; kendall +1.00; pairwise 1.00; same best policy yes (n=9) |
| low_rank_0.25 | spearman +0.92; kendall +0.78; pairwise 0.89; same best policy no (n=9) | spearman +0.97; kendall +0.89; pairwise 0.94; same best policy yes (n=9) |

Ranking, best first: simulator: noise_0.2 > actor > noise_0.5 > hold2 > noise_1.0 > half > random > inverted > zero
- baseline: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- baseline_reseed: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > zero > random > inverted
- gumbel: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- bf16_autocast: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- low_rank_0.5: actor > noise_0.2 > hold2 > noise_0.5 > half > noise_1.0 > random > zero > inverted
- low_rank_0.25: actor > noise_0.2 > hold2 > noise_0.5 > noise_1.0 > half > zero > random > inverted
