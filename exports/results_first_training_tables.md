## Cold start: unseen test users (README protocol)

### Regularization search on validation users (early stopping on validation users)

| Model | Weight decay | Dropout | Min count | Users treated as new | Val RMSE | Val within-rater Spearman | Val slope | Epochs |
|---|---|---|---|---|---|---|---|---|
| two-tower | 0.1 | 0.3 | 10 | – | 0.1834 | 0.571 | 0.90 | 14 |
| two-tower | 0.01 | 0.3 | 10 | – | 0.1834 | 0.571 | 0.90 | 14 |
| two-tower | 0.0001 | 0.3 | 10 | – | 0.1834 | 0.571 | 0.89 | 14 |
| two-tower | 0.0001 | 0.1 | 10 | – | 0.1846 | 0.573 | 0.92 | 14 |
| two-tower | 0.01 | 0.1 | 10 | – | 0.1846 | 0.573 | 0.92 | 14 |
| two-tower | 0.1 | 0.1 | 10 | – | 0.1846 | 0.571 | 0.92 | 14 |
| two-tower | 0.1 | 0.3 | 2 | – | 0.1941 | 0.546 | 0.85 | 11 |
| two-tower | 0.01 | 0.3 | 2 | – | 0.1942 | 0.546 | 0.85 | 11 |
| two-tower | 0.0001 | 0.3 | 2 | – | 0.1942 | 0.546 | 0.85 | 11 |
| two-tower | 0.1 | 0.1 | 2 | – | 0.1950 | 0.537 | 0.84 | 12 |
| two-tower | 0.01 | 0.1 | 2 | – | 0.1950 | 0.537 | 0.84 | 12 |
| two-tower | 0.0001 | 0.1 | 2 | – | 0.1950 | 0.537 | 0.84 | 12 |
| two-tower-gnn | 0.1 | 0.3 | 10 | 0.5 | 0.1826 | 0.589 | 1.00 | 32 |
| two-tower-gnn | 0.01 | 0.3 | 10 | 0.5 | 0.1826 | 0.590 | 1.00 | 32 |
| two-tower-gnn | 0.0001 | 0.3 | 10 | 0.5 | 0.1826 | 0.591 | 1.00 | 32 |
| two-tower-gnn | 0.1 | 0.1 | 10 | 0.5 | 0.1834 | 0.587 | 0.99 | 32 |
| two-tower-gnn | 0.01 | 0.1 | 10 | 0.5 | 0.1834 | 0.589 | 0.99 | 32 |
| two-tower-gnn | 0.0001 | 0.1 | 10 | 0.5 | 0.1834 | 0.589 | 0.99 | 32 |
| two-tower-gnn | 0.1 | 0.3 | 10 | 0.8 | 0.1835 | 0.570 | 0.95 | 23 |
| two-tower-gnn | 0.01 | 0.3 | 10 | 0.8 | 0.1836 | 0.570 | 0.95 | 23 |
| two-tower-gnn | 0.0001 | 0.3 | 10 | 0.8 | 0.1836 | 0.570 | 0.95 | 23 |
| two-tower-gnn | 0.1 | 0.1 | 10 | 0.8 | 0.1843 | 0.571 | 0.97 | 22 |
| two-tower-gnn | 0.01 | 0.1 | 10 | 0.8 | 0.1843 | 0.572 | 0.97 | 22 |
| two-tower-gnn | 0.0001 | 0.1 | 10 | 0.8 | 0.1843 | 0.572 | 0.97 | 22 |
| two-tower-gnn | 0.1 | 0.3 | 2 | 0.8 | 0.1919 | 0.529 | 0.96 | 20 |
| two-tower-gnn | 0.01 | 0.3 | 2 | 0.8 | 0.1919 | 0.528 | 0.96 | 20 |
| two-tower-gnn | 0.0001 | 0.3 | 2 | 0.8 | 0.1919 | 0.528 | 0.96 | 20 |
| two-tower-gnn | 0.1 | 0.1 | 2 | 0.8 | 0.1922 | 0.527 | 0.96 | 20 |
| two-tower-gnn | 0.01 | 0.1 | 2 | 0.8 | 0.1922 | 0.526 | 0.96 | 20 |
| two-tower-gnn | 0.0001 | 0.1 | 2 | 0.8 | 0.1922 | 0.527 | 0.96 | 20 |
| two-tower-gnn | 0.1 | 0.3 | 2 | 0.5 | 0.1924 | 0.548 | 0.89 | 32 |
| two-tower-gnn | 0.01 | 0.3 | 2 | 0.5 | 0.1925 | 0.551 | 0.89 | 32 |
| two-tower-gnn | 0.0001 | 0.3 | 2 | 0.5 | 0.1925 | 0.551 | 0.89 | 32 |
| two-tower-gnn | 0.1 | 0.1 | 2 | 0.5 | 0.1935 | 0.548 | 0.92 | 29 |
| two-tower-gnn | 0.01 | 0.1 | 2 | 0.5 | 0.1936 | 0.548 | 0.92 | 29 |
| two-tower-gnn | 0.0001 | 0.1 | 2 | 0.5 | 0.1936 | 0.548 | 0.92 | 29 |
| two-tower-gnn | 0.1 | 0.3 | 10 | 0 | 0.2104 | 0.424 | 1.44 | 14 |
| two-tower-gnn | 0.1 | 0.1 | 10 | 0 | 0.2104 | 0.425 | 1.43 | 14 |
| two-tower-gnn | 0.01 | 0.1 | 10 | 0 | 0.2105 | 0.425 | 1.43 | 14 |
| two-tower-gnn | 0.0001 | 0.1 | 10 | 0 | 0.2105 | 0.425 | 1.43 | 14 |
| two-tower-gnn | 0.01 | 0.3 | 10 | 0 | 0.2105 | 0.424 | 1.44 | 14 |
| two-tower-gnn | 0.0001 | 0.3 | 10 | 0 | 0.2105 | 0.424 | 1.43 | 14 |
| two-tower-gnn | 0.1 | 0.3 | 2 | 0 | 0.2139 | 0.426 | 1.28 | 14 |
| two-tower-gnn | 0.01 | 0.3 | 2 | 0 | 0.2139 | 0.426 | 1.28 | 14 |
| two-tower-gnn | 0.0001 | 0.3 | 2 | 0 | 0.2139 | 0.426 | 1.28 | 14 |
| two-tower-gnn | 0.1 | 0.1 | 2 | 0 | 0.2152 | 0.418 | 1.30 | 14 |
| two-tower-gnn | 0.01 | 0.1 | 2 | 0 | 0.2152 | 0.414 | 1.30 | 14 |
| two-tower-gnn | 0.0001 | 0.1 | 2 | 0 | 0.2152 | 0.414 | 1.30 | 14 |

### Test users

**Ranking within each rater, per direction** (global mean = a random order):

| Model | man->woman Spearman | woman->man Spearman | man->woman NDCG@3 | woman->man NDCG@3 | Top-3 lift (all) |
|---|---|---|---|---|---|
| global-mean | 0.052 | 0.021 | 0.614 | 0.590 | 1.005 |
| two-tower (first training) | 0.509 ± 0.014 | 0.530 ± 0.015 | 0.833 ± 0.004 | 0.830 ± 0.006 | 1.429 ± 0.007 |
| two-tower-gnn (first training) | 0.517 ± 0.007 | 0.533 ± 0.015 | 0.827 ± 0.006 | 0.827 ± 0.008 | 1.406 ± 0.010 |
| two-tower | 0.554 ± 0.004 | 0.591 ± 0.012 | 0.847 ± 0.002 | 0.830 ± 0.005 | 1.432 ± 0.009 |
| two-tower-gnn | 0.566 ± 0.012 | 0.593 ± 0.009 | 0.848 ± 0.009 | 0.830 ± 0.005 | 1.436 ± 0.008 |

**Error per direction** (within-rater = after removing each rater's average):

| Model | man->woman RMSE | woman->man RMSE | man->woman within-rater RMSE | woman->man within-rater RMSE | Within-rater R² (all) | Pooled R² (all) |
|---|---|---|---|---|---|---|
| global-mean | 0.243 | 0.229 | 0.183 | 0.172 | 0.000 | -0.002 |
| two-tower (first training) | 0.239 ± 0.001 | 0.226 ± 0.004 | 0.170 ± 0.001 | 0.159 ± 0.003 | 0.151 ± 0.019 | 0.034 ± 0.020 |
| two-tower-gnn (first training) | 0.227 ± 0.002 | 0.215 ± 0.003 | 0.157 ± 0.001 | 0.147 ± 0.002 | 0.270 ± 0.012 | 0.121 ± 0.015 |
| two-tower | 0.181 ± 0.001 | 0.181 ± 0.002 | 0.137 ± 0.001 | 0.133 ± 0.001 | 0.424 ± 0.005 | 0.412 ± 0.004 |
| two-tower-gnn | 0.179 ± 0.002 | 0.178 ± 0.002 | 0.135 ± 0.001 | 0.132 ± 0.001 | 0.434 ± 0.011 | 0.426 ± 0.012 |

**Calibration and matches** (143 pairs rated both ways; slope 1 is ideal, under 1 means too extreme):

| Model | Rating ECE | Rating slope | Match ECE | Match slope | Expected matches pred / obs | Match-chance Spearman | Top-10% observed match chance (mean) | Top-10% lift |
|---|---|---|---|---|---|---|---|---|
| global-mean | 0.011 | – | 0.045 | -0.03 | 14.8 / 21.2 | 0.045 | 0.130 (0.148) | 0.88 |
| two-tower (first training) | 0.089 ± 0.002 | 0.52 ± 0.01 | 0.052 ± 0.005 | 0.69 ± 0.03 | 18.6 ± 1.1 / 21.2 | 0.696 ± 0.016 | 0.324 ± 0.018 (0.148) | 2.18 ± 0.12 |
| two-tower-gnn (first training) | 0.062 ± 0.002 | 0.67 ± 0.02 | 0.065 ± 0.002 | 1.34 ± 0.06 | 11.9 ± 0.3 / 21.2 | 0.630 ± 0.007 | 0.339 ± 0.022 (0.148) | 2.28 ± 0.15 |
| two-tower | 0.025 ± 0.001 | 0.94 ± 0.04 | 0.033 ± 0.004 | 1.04 ± 0.06 | 17.0 ± 0.5 / 21.2 | 0.715 ± 0.004 | 0.335 ± 0.010 (0.148) | 2.26 ± 0.06 |
| two-tower-gnn | 0.025 ± 0.004 | 1.04 ± 0.04 | 0.035 ± 0.006 | 1.14 ± 0.12 | 17.6 ± 1.0 / 21.2 | 0.725 ± 0.013 | 0.324 ± 0.036 (0.148) | 2.18 ± 0.24 |

**The two directions of the same pair** (A = the man in mixed pairs):

| Model | A→B RMSE | B→A RMSE | Asymmetry corr. | Asymmetry sign right (|Δ| ≥ 0.2) | Pred. mean |Δ| (obs.) |
|---|---|---|---|---|---|
| global-mean | 0.245 | 0.244 | – | 0.000 | 0.000 (0.169) |
| two-tower (first training) | 0.211 ± 0.001 | 0.212 ± 0.003 | 0.269 ± 0.014 | 0.641 ± 0.030 | 0.166 ± 0.006 (0.169) |
| two-tower-gnn (first training) | 0.204 ± 0.002 | 0.229 ± 0.003 | 0.268 ± 0.018 | 0.605 ± 0.034 | 0.136 ± 0.008 (0.169) |
| two-tower | 0.183 ± 0.002 | 0.195 ± 0.002 | 0.287 ± 0.017 | 0.655 ± 0.030 | 0.099 ± 0.003 (0.169) |
| two-tower-gnn | 0.184 ± 0.004 | 0.191 ± 0.002 | 0.304 ± 0.019 | 0.655 ± 0.057 | 0.087 ± 0.005 (0.169) |

### Validation users (used for early stopping and the search, so optimistic for the new models)

**Ranking within each rater, per direction** (global mean = a random order):

| Model | man->woman Spearman | woman->man Spearman | man->woman NDCG@3 | woman->man NDCG@3 | Top-3 lift (all) |
|---|---|---|---|---|---|
| global-mean | -0.014 | 0.006 | 0.652 | 0.604 | 1.028 |
| two-tower (first training) | 0.546 ± 0.008 | 0.557 ± 0.014 | 0.856 ± 0.004 | 0.842 ± 0.004 | 1.383 ± 0.007 |
| two-tower-gnn (first training) | 0.544 ± 0.007 | 0.534 ± 0.019 | 0.863 ± 0.004 | 0.824 ± 0.014 | 1.370 ± 0.014 |
| two-tower | 0.566 ± 0.008 | 0.582 ± 0.008 | 0.865 ± 0.003 | 0.855 ± 0.004 | 1.405 ± 0.005 |
| two-tower-gnn | 0.586 ± 0.008 | 0.597 ± 0.005 | 0.867 ± 0.007 | 0.859 ± 0.004 | 1.413 ± 0.010 |

**Error per direction** (within-rater = after removing each rater's average):

| Model | man->woman RMSE | woman->man RMSE | man->woman within-rater RMSE | woman->man within-rater RMSE | Within-rater R² (all) | Pooled R² (all) |
|---|---|---|---|---|---|---|
| global-mean | 0.245 | 0.228 | 0.188 | 0.182 | 0.000 | -0.000 |
| two-tower (first training) | 0.237 ± 0.004 | 0.234 ± 0.003 | 0.151 ± 0.003 | 0.170 ± 0.002 | 0.252 ± 0.015 | 0.014 ± 0.027 |
| two-tower-gnn (first training) | 0.238 ± 0.001 | 0.220 ± 0.001 | 0.155 ± 0.003 | 0.158 ± 0.003 | 0.285 ± 0.023 | 0.063 ± 0.008 |
| two-tower | 0.184 ± 0.002 | 0.183 ± 0.001 | 0.132 ± 0.002 | 0.148 ± 0.001 | 0.433 ± 0.009 | 0.401 ± 0.005 |
| two-tower-gnn | 0.184 ± 0.002 | 0.181 ± 0.001 | 0.133 ± 0.002 | 0.146 ± 0.001 | 0.436 ± 0.006 | 0.409 ± 0.009 |

**Calibration and matches** (74 pairs rated both ways; slope 1 is ideal, under 1 means too extreme):

| Model | Rating ECE | Rating slope | Match ECE | Match slope | Expected matches pred / obs | Match-chance Spearman | Top-10% observed match chance (mean) | Top-10% lift |
|---|---|---|---|---|---|---|---|---|
| global-mean | 0.013 | – | 0.044 | -0.12 | 7.6 / 9.4 | 0.100 | 0.052 (0.128) | 0.41 |
| two-tower (first training) | 0.090 ± 0.003 | 0.51 ± 0.01 | 0.066 ± 0.006 | 0.47 ± 0.03 | 7.3 ± 0.4 / 9.4 | 0.686 ± 0.026 | 0.213 ± 0.030 (0.128) | 1.67 ± 0.24 |
| two-tower-gnn (first training) | 0.065 ± 0.002 | 0.57 ± 0.01 | 0.056 ± 0.004 | 1.04 ± 0.11 | 5.4 ± 0.1 / 9.4 | 0.549 ± 0.029 | 0.264 ± 0.040 (0.128) | 2.07 ± 0.32 |
| two-tower | 0.021 ± 0.002 | 0.92 ± 0.03 | 0.040 ± 0.008 | 1.04 ± 0.06 | 7.4 ± 0.2 / 9.4 | 0.732 ± 0.018 | 0.220 ± 0.011 (0.128) | 1.73 ± 0.08 |
| two-tower-gnn | 0.024 ± 0.005 | 1.01 ± 0.05 | 0.036 ± 0.004 | 1.16 ± 0.16 | 7.6 ± 0.5 / 9.4 | 0.740 ± 0.033 | 0.236 ± 0.012 (0.128) | 1.85 ± 0.10 |

**The two directions of the same pair** (A = the man in mixed pairs):

| Model | A→B RMSE | B→A RMSE | Asymmetry corr. | Asymmetry sign right (|Δ| ≥ 0.2) | Pred. mean |Δ| (obs.) |
|---|---|---|---|---|---|
| global-mean | 0.252 | 0.234 | – | 0.000 | 0.000 (0.156) |
| two-tower (first training) | 0.216 ± 0.005 | 0.236 ± 0.006 | 0.338 ± 0.028 | 0.638 ± 0.026 | 0.199 ± 0.002 (0.156) |
| two-tower-gnn (first training) | 0.250 ± 0.003 | 0.224 ± 0.004 | 0.184 ± 0.026 | 0.590 ± 0.026 | 0.171 ± 0.005 (0.156) |
| two-tower | 0.182 ± 0.001 | 0.194 ± 0.002 | 0.252 ± 0.031 | 0.667 ± 0.048 | 0.088 ± 0.002 (0.156) |
| two-tower-gnn | 0.187 ± 0.009 | 0.192 ± 0.006 | 0.192 ± 0.086 | 0.590 ± 0.120 | 0.083 ± 0.003 (0.156) |

### Fit on training ratings (secondary)

| Model | Parameters k | Train n | Train RMSE | Train R² | AIC | BIC | Epochs |
|---|---|---|---|---|---|---|---|
| global-mean | 2 | 41,276 | 0.229 | 0.000 | -4,408 | -4,391 | – |
| two-tower (first training) | 138,052 | 41,276 | 0.070 ± 0.002 | 0.907 ± 0.005 | 173,430 ± 2,081 | 1,364,547 ± 2,081 | 109.4 ± 10.7 |
| two-tower-gnn (first training) | 142,474 | 41,276 | 0.081 ± 0.002 | 0.874 ± 0.006 | 195,054 ± 1,939 | 1,424,325 ± 1,939 | 143.2 ± 15.5 |
| two-tower | 72,900 | 41,276 | 0.152 ± 0.002 | 0.559 ± 0.011 | 107,568 ± 1,034 | 736,552 ± 1,034 | 14.4 ± 0.5 |
| two-tower-gnn | 77,322 | 41,276 | 0.142 ± 0.002 | 0.615 ± 0.010 | 110,847 ± 1,061 | 777,984 ± 1,061 | 30.8 ± 3.7 |

### Model forecast for test users (all compatible pairs, unrated)

| Model | Compatible pairs | Predicted expected matches | Top-10 mean match chance | Random mean match chance | Top-10 lift |
|---|---|---|---|---|---|
| two-tower | 37,244 | 4,749 ± 140 | 0.275 ± 0.011 | 0.128 ± 0.004 | 2.16 ± 0.06 |
| two-tower-gnn | 37,244 | 4,842 ± 249 | 0.259 ± 0.016 | 0.130 ± 0.007 | 1.99 ± 0.06 |

## Warm start: held-out pairs among training users

**Ranking within each rater, per direction** (global mean = a random order):

| Model | man->woman Spearman | woman->man Spearman | man->woman NDCG@3 | woman->man NDCG@3 | Top-3 lift (all) |
|---|---|---|---|---|---|
| global-mean | 0.045 ± 0.022 | 0.055 ± 0.019 | 0.651 ± 0.007 | 0.630 ± 0.015 | 0.998 ± 0.012 |
| rater+target-mean | 0.228 ± 0.011 | 0.243 ± 0.019 | 0.708 ± 0.006 | 0.695 ± 0.009 | 1.069 ± 0.011 |
| two-tower | 0.736 ± 0.007 | 0.730 ± 0.005 | 0.937 ± 0.003 | 0.936 ± 0.003 | 1.439 ± 0.006 |
| two-tower-gnn | 0.709 ± 0.008 | 0.709 ± 0.009 | 0.924 ± 0.006 | 0.926 ± 0.003 | 1.424 ± 0.005 |

**Error per direction** (within-rater = after removing each rater's average):

| Model | man->woman RMSE | woman->man RMSE | man->woman within-rater RMSE | woman->man within-rater RMSE | Within-rater R² (all) | Pooled R² (all) |
|---|---|---|---|---|---|---|
| global-mean | 0.235 ± 0.001 | 0.222 ± 0.001 | 0.183 ± 0.003 | 0.163 ± 0.001 | 0.000 | -0.000 |
| rater+target-mean | 0.197 ± 0.002 | 0.177 ± 0.002 | 0.180 ± 0.003 | 0.161 ± 0.002 | 0.034 ± 0.007 | 0.331 ± 0.009 |
| two-tower | 0.099 ± 0.001 | 0.095 ± 0.002 | 0.089 ± 0.001 | 0.086 ± 0.002 | 0.745 ± 0.009 | 0.821 ± 0.004 |
| two-tower-gnn | 0.106 ± 0.001 | 0.102 ± 0.003 | 0.094 ± 0.001 | 0.091 ± 0.002 | 0.714 ± 0.011 | 0.793 ± 0.007 |

**Calibration and matches** (235 ± 18 pairs rated both ways; slope 1 is ideal, under 1 means too extreme):

| Model | Rating ECE | Rating slope | Match ECE | Match slope | Expected matches pred / obs | Match-chance Spearman | Top-10% observed match chance (mean) | Top-10% lift |
|---|---|---|---|---|---|---|---|---|
| global-mean | 0.005 ± 0.002 | -0.26 ± 0.46 | 0.028 ± 0.011 | 0.58 ± 0.46 | 24.3 ± 1.9 / 30.8 ± 3.8 | 0.006 ± 0.060 | 0.119 ± 0.024 (0.131 ± 0.011) | 0.91 ± 0.15 |
| rater+target-mean | 0.021 ± 0.002 | 0.96 ± 0.02 | 0.043 ± 0.008 | 1.33 ± 0.19 | 25.9 ± 2.6 / 30.8 ± 3.8 | 0.583 ± 0.088 | 0.341 ± 0.021 (0.131 ± 0.011) | 2.61 ± 0.22 |
| two-tower | 0.008 ± 0.001 | 0.97 ± 0.01 | 0.008 ± 0.004 | 0.96 ± 0.08 | 31.0 ± 3.1 / 30.8 ± 3.8 | 0.936 ± 0.008 | 0.378 ± 0.039 (0.131 ± 0.011) | 2.89 ± 0.18 |
| two-tower-gnn | 0.008 ± 0.001 | 0.99 ± 0.01 | 0.009 ± 0.005 | 0.97 ± 0.09 | 31.0 ± 2.8 / 30.8 ± 3.8 | 0.920 ± 0.010 | 0.367 ± 0.037 (0.131 ± 0.011) | 2.81 ± 0.16 |

**The two directions of the same pair** (A = the man in mixed pairs):

| Model | A→B RMSE | B→A RMSE | Asymmetry corr. | Asymmetry sign right (|Δ| ≥ 0.2) | Pred. mean |Δ| (obs.) |
|---|---|---|---|---|---|
| global-mean | 0.233 ± 0.010 | 0.219 ± 0.005 | – | 0.000 | 0.000 (0.184 ± 0.006) |
| rater+target-mean | 0.194 ± 0.014 | 0.179 ± 0.004 | 0.623 ± 0.048 | 0.869 ± 0.034 | 0.149 ± 0.009 (0.184 ± 0.006) |
| two-tower | 0.097 ± 0.006 | 0.097 ± 0.007 | 0.840 ± 0.017 | 0.965 ± 0.018 | 0.166 ± 0.005 (0.184 ± 0.006) |
| two-tower-gnn | 0.108 ± 0.005 | 0.105 ± 0.006 | 0.819 ± 0.018 | 0.947 ± 0.026 | 0.158 ± 0.005 (0.184 ± 0.006) |

### Fit on training ratings (secondary)

| Model | Parameters k | Train n | Train RMSE | Train R² | AIC | BIC | Epochs |
|---|---|---|---|---|---|---|---|
| global-mean | 2 | 33,031 ± 18 | 0.229 | 0.000 | -3,498 ± 40 | -3,481 ± 40 | – |
| rater+target-mean | 2,562 | 33,031 ± 18 | 0.176 | 0.415 ± 0.002 | -16,086 ± 139 | 5,448 ± 139 | – |
| two-tower | 138,052 | 33,031 ± 18 | 0.068 ± 0.002 | 0.913 ± 0.005 | 191,995 ± 1,944 | 1,352,351 ± 1,963 | 112.6 ± 12.8 |
| two-tower-gnn | 142,474 | 33,031 ± 18 | 0.086 ± 0.002 | 0.859 ± 0.008 | 216,620 ± 1,762 | 1,414,143 ± 1,798 | 139.4 ± 16.5 |
