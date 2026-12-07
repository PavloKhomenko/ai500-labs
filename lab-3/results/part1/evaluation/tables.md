# Part 1 evaluation

Paired comparisons: exact McNemar test and paired bootstrap (10000 resamples) on the same problems. Accuracy intervals: Wilson 95%.

## GSM8K (300 problems)

| configuration | accuracy % [95% CI] | tokens/pass | mean tokens | cut/empty % | Δ vs parent, pts [95% CI] | parent-only / diffusion-only | McNemar p |
|---|---|---|---|---|---|---|---|
| parent | 74.7 [69.5, 79.3] | 1.00 | 304 | 3.0 | — | — | — |
| threshold_1.0 | 69.3 [63.9, 74.3] | 0.99 | 294 | 1.7 | -5.3 [-11.0, +0.3] | 46 / 30 | 0.085 |
| threshold_0.9 | 67.0 [61.5, 72.1] | 2.69 | 294 | 1.7 | -7.7 [-13.3, -1.7] | 52 / 29 | 0.014 |
| threshold_0.8 | 66.3 [60.8, 71.4] | 3.08 | 298 | 2.3 | -8.3 [-14.3, -2.3] | 57 / 32 | 0.011 |
| threshold_0.7 | 63.0 [57.4, 68.3] | 3.43 | 294 | 1.3 | -11.7 [-18.0, -5.3] | 65 / 30 | <0.001 |
| threshold_0.5 | 53.7 [48.0, 59.2] | 4.06 | 292 | 1.7 | -21.0 [-27.3, -14.7] | 84 / 21 | <0.001 |
| low_confidence_2 | 61.0 [55.4, 66.3] | 1.85 | 291 | 3.0 | -13.7 [-19.3, -8.3] | 60 / 19 | <0.001 |
| low_confidence_4 | 46.7 [41.1, 52.3] | 3.45 | 296 | 9.0 | -28.0 [-34.7, -21.3] | 104 / 20 | <0.001 |
| margin_2 | 62.3 [56.7, 67.6] | 1.85 | 291 | 1.7 | -12.3 [-18.0, -6.7] | 60 / 23 | <0.001 |
| margin_4 | 46.3 [40.8, 52.0] | 3.46 | 302 | 7.0 | -28.3 [-34.7, -21.7] | 105 / 20 | <0.001 |
| random_1 | 59.0 [53.4, 64.4] | 0.99 | 298 | 2.0 | -15.7 [-21.7, -9.7] | 69 / 22 | <0.001 |
| random_2 | 51.7 [46.0, 57.3] | 1.85 | 302 | 3.3 | -23.0 [-29.0, -17.0] | 87 / 18 | <0.001 |
| random_4 | 32.3 [27.3, 37.8] | 3.44 | 325 | 20.7 | -42.3 [-48.3, -36.3] | 135 / 8 | <0.001 |

## HumanEval pass@1 (164 problems)

| configuration | accuracy % [95% CI] | tokens/pass | mean tokens | cut/empty % | Δ vs parent, pts [95% CI] | parent-only / diffusion-only | McNemar p |
|---|---|---|---|---|---|---|---|
| parent | 59.1 [51.5, 66.4] | 0.99 | 187 | 1.8 | — | — | — |
| threshold_1.0 | 40.9 [33.6, 48.5] | 0.99 | 251 | 3.7 | -18.3 [-26.2, -10.4] | 39 / 9 | <0.001 |
| threshold_0.9 | 39.0 [31.9, 46.7] | 2.06 | 250 | 3.7 | -20.1 [-28.0, -12.2] | 41 / 8 | <0.001 |

## Confidence-ordered vs random unmasking (GSM8K)

k = 1 confidence is tau = 1.0 (equal to low-confidence k = 1, step 3).

| k | confidence-ordered % | random % | best confidence − random, pts [95% CI] | McNemar p |
|---|---|---|---|---|
| 1 | threshold_1.0 69.3 | 59.0 | +10.3 [+5.0, +16.0] | <0.001 |
| 2 | low_confidence_2 61.0, margin_2 62.3 | 51.7 | +10.7 [+5.0, +16.3] | <0.001 |
| 4 | low_confidence_4 46.7, margin_4 46.3 | 32.3 | +14.3 [+8.0, +20.7] | <0.001 |

## Timing

| configuration | batch | tokens/s | calls/token | ms/call | speedup | calls ratio | time-per-call ratio | GSM8K accuracy % (300) |
|---|---|---|---|---|---|---|---|---|
| parent | 1 | 28.2 | 1.003 | 35.3 | 1.00 | 1.00 | 1.000 | 74.7 |
| threshold_1.0 | 1 | 25.1 | 1.007 | 39.6 | 0.89 | 1.00 | 0.892 | 69.3 |
| threshold_0.9 | 1 | 68.9 | 0.365 | 39.8 | 2.44 | 2.75 | 0.887 | 67.0 |
| threshold_0.7 | 1 | 87.6 | 0.285 | 40.1 | 3.10 | 3.53 | 0.880 | 63.0 |
| margin_2 | 1 | 46.2 | 0.539 | 40.2 | 1.64 | 1.86 | 0.879 | 62.3 |
| parent | 4 | 75.3 | 0.316 | 42.0 | 1.00 | 1.00 | 1.000 | 74.7 |
| threshold_0.9 | 4 | 208.1 | 0.116 | 41.4 | 2.76 | 2.72 | 1.015 | 67.0 |
| parent | 16 | 229.2 | 0.099 | 44.1 | 1.00 | 1.00 | 1.000 | 74.7 |
| threshold_0.9 | 16 | 319.2 | 0.033 | 93.8 | 1.39 | 2.96 | 0.471 | 67.0 |

## Figures

![accuracy_vs_tokens_per_pass.png](accuracy_vs_tokens_per_pass.png)
![accuracy_vs_speed.png](accuracy_vs_speed.png)
![speedup_vs_batch.png](speedup_vs_batch.png)
