## Live study: real participants as new users

472 compatible ratings of 870 (29 raters, 34 participants). Models trained on synthetic ratings only; 5 seeds, mean ± sd.

**Ranking within each rater, per direction** (global mean = a random order):

| Model | man->woman Spearman | woman->man Spearman | man->woman NDCG@3 | woman->man NDCG@3 | Top-3 lift (all) |
|---|---|---|---|---|---|
| global-mean (random order) | 0.009 ± 0.069 | 0.021 ± 0.063 | 0.728 ± 0.028 | 0.577 ± 0.033 | 0.968 ± 0.043 |
| two-tower | -0.022 ± 0.002 | 0.141 ± 0.017 | 0.698 ± 0.014 | 0.749 ± 0.008 | 1.115 ± 0.011 |
| two-tower-gnn | -0.029 ± 0.022 | 0.115 ± 0.027 | 0.699 ± 0.015 | 0.752 ± 0.014 | 1.114 ± 0.012 |

**Error per direction** (within-rater = after removing each rater's average):

| Model | man->woman RMSE | woman->man RMSE | man->woman within-rater RMSE | woman->man within-rater RMSE | Within-rater R² (all) | Pooled R² (all) |
|---|---|---|---|---|---|---|
| global-mean (random order) | 0.370 | 0.285 | 0.171 | 0.217 | 0.000 | -0.787 |
| two-tower | 0.379 ± 0.004 | 0.327 ± 0.005 | 0.226 ± 0.003 | 0.242 ± 0.004 | -0.454 ± 0.040 | -1.043 ± 0.047 |
| two-tower-gnn | 0.367 ± 0.002 | 0.319 ± 0.002 | 0.215 ± 0.005 | 0.236 ± 0.003 | -0.345 ± 0.039 | -0.926 ± 0.012 |

**Calibration and matches** (146 pairs rated both ways; slope 1 is ideal, under 1 means too extreme):

| Model | Rating ECE | Rating slope | Match ECE | Match slope | Expected matches pred / obs | Match-chance Spearman | Top-10% observed match chance (mean) | Top-10% lift |
|---|---|---|---|---|---|---|---|---|
| global-mean (random order) | 0.224 | – | 0.176 | – | 15.1 / 40.8 | -0.045 ± 0.097 | 0.260 ± 0.037 (0.280) | 0.93 ± 0.13 |
| two-tower | 0.216 ± 0.008 | 0.02 ± 0.02 | 0.147 ± 0.004 | -0.15 ± 0.03 | 20.2 ± 0.5 / 40.8 | 0.014 ± 0.009 | 0.251 ± 0.013 (0.280) | 0.90 ± 0.05 |
| two-tower-gnn | 0.207 ± 0.006 | 0.02 ± 0.02 | 0.147 ± 0.006 | -0.18 ± 0.04 | 20.3 ± 1.2 / 40.8 | -0.015 ± 0.014 | 0.241 ± 0.021 (0.280) | 0.86 ± 0.07 |

**The two directions of the same pair** (A = the man in mixed pairs):

| Model | A→B RMSE | B→A RMSE | Asymmetry corr. | Asymmetry sign right (|Δ| ≥ 0.2) | Pred. mean |Δ| (obs.) |
|---|---|---|---|---|---|
| global-mean (random order) | 0.364 | 0.276 | 0.043 ± 0.069 | 0.516 ± 0.039 | 0.000 (0.266) |
| two-tower | 0.374 ± 0.005 | 0.325 ± 0.004 | 0.074 ± 0.016 | 0.630 ± 0.017 | 0.098 ± 0.004 (0.266) |
| two-tower-gnn | 0.362 ± 0.002 | 0.315 ± 0.002 | 0.057 ± 0.023 | 0.625 ± 0.014 | 0.087 ± 0.002 (0.266) |

**Likes** (score ≥ 0.6667, 7 on the 1 to 10 scale):

| Model | Liked AUC | Precision@3 (random) | Precision@3 lift | Mutual-like AUC | Top-10% pairs mutual (all) | Top-10% mutual lift |
|---|---|---|---|---|---|---|
| global-mean (random order) | 0.502 ± 0.024 | 0.368 ± 0.033 (0.377) | 0.97 ± 0.09 | 0.463 ± 0.068 | 0.086 ± 0.032 (0.123) | 0.70 ± 0.26 |
| two-tower | 0.504 ± 0.006 | 0.418 ± 0.013 (0.377) | 1.11 ± 0.03 | 0.486 ± 0.015 | 0.114 ± 0.039 (0.123) | 0.93 ± 0.32 |
| two-tower-gnn | 0.503 ± 0.004 | 0.441 ± 0.017 (0.377) | 1.17 ± 0.05 | 0.462 ± 0.017 | 0.100 ± 0.039 (0.123) | 0.81 ± 0.32 |

**Share of real profile values the model knows** (school is set to the synthetic value; unknown values with untrained weights contribute nothing):

| Field | two-tower | two-tower-gnn |
|---|---|---|
| gender | 100% | 100% |
| interested_in | 91% | 91% |
| looking_for | 100% | 100% |
| religion | 82% | 82% |
| school | 100% | 100% |
| major | 76% | 76% |
| job | 3% | 3% |
| interests | 19% | 19% |
| clubs | 4% | 4% |
