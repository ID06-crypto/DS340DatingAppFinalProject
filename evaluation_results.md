# Evaluation results: real participants

Do the two-tower models, trained only on synthetic ratings, predict how real people rate each other?

**In short: no, not yet.** Both models rank new synthetic users well (within-rater Spearman 0.57 to 0.58). On real participants this drops to 0.05, and the 95% interval across raters includes zero. Their errors are also larger than always predicting the average.

## What was evaluated

- **Ground truth:** the live study export from 2026-12-08: 34 participants and 870 ratings.
- **Ratings scored:** only the 472 **compatible** ratings from 29 raters, meaning the target's gender is one the rater asked to see. The app never shows anyone else, and the synthetic training data contains no other pairs. 146 pairs were rated in both directions, and 18 of those are mutual likes.
- **Training:** both models are trained exactly as in the cold-start setting of `results_first_training.md`. They learn from the 41,276 synthetic ratings between train users, stop early on the synthetic validation users, and use the regularization that setting chose. No real rating was used for training or tuning. Every participant is a new user to the model.
- **Baseline:** the average synthetic training rating for every pair, with ties broken at random. This matches what `CompatibleRandomMatcher` does.
- **Seeds:** 5. Results are shown as mean ± sd across seeds. Seeds change only the model's random initialization and training order, not the data, so they understate the real uncertainty. Figure 4 shows the larger uncertainty that comes from having only 29 raters.

## Results

| | Baseline | Two-tower | Two-tower + GNN |
|---|---|---|---|
| RMSE (lower is better) | **0.338** | 0.362 ± 0.004 | 0.351 ± 0.001 |
| Within-rater Spearman, all raters | 0.01 ± 0.05 | 0.05 ± 0.01 | 0.04 ± 0.02 |
| Within-rater Spearman, women rating men | 0.02 ± 0.06 | **0.14 ± 0.02** | 0.12 ± 0.03 |
| Within-rater Spearman, men rating women | 0.01 ± 0.07 | −0.02 ± 0.00 | −0.03 ± 0.02 |
| Liked vs not liked, AUC (0.5 = chance) | 0.50 | 0.50 | 0.50 |
| Precision@3 (random 0.38) | 0.37 | 0.42 | 0.44 |
| Average prediction (real average 0.55) | 0.32 | 0.34 | 0.34 |

The full tables are in `exports/ground_truth_evaluation_tables.md`.

## Graphs

### 1. Training loss by epoch

![Training loss by epoch](exports/figures/ground_truth/1_loss_by_epoch.png)

Both models train as they should on synthetic data. The two-tower model's validation loss bottoms out at epoch 6 or 7 and then rises while the training loss keeps falling. That's overfitting, and early stopping keeps the best epoch. The GNN model learns more slowly and keeps its best epoch between 18 and 28. All five seeds agree closely. Both losses are binary cross-entropy against soft labels (scores from 0 to 1), so they can't reach 0. The GNN's training loss is measured on the ratings used as labels each epoch, not on all of them.

These curves come from synthetic users only. Loss on the real participants isn't tracked during training, so they can't show whether a different stopping epoch would help on real people.

#### RMSE by epoch, training and validation

![RMSE by epoch on training ratings](exports/figures/ground_truth/8_rmse_by_epoch_training.png)

![RMSE by epoch on validation users](exports/figures/ground_truth/9_rmse_by_epoch_validation.png)

The same runs measured as RMSE, with the RMSE of always predicting the mean training rating as a dashed line. On the training ratings both models keep improving, down to about 0.14. On the validation users, the two-tower model is best at epochs 6 to 7, with RMSE about 0.183, and gets worse after that. The GNN reaches about 0.180 to 0.185 more slowly. Both are well below predicting the mean (0.237) on synthetic users. On real participants they aren't (see the results table above). Training RMSE is measured without dropout, and for the GNN with every training rating in its graph.

### 2. The gap between synthetic and real users

![Synthetic vs real](exports/figures/ground_truth/2_synthetic_vs_real.png)

This is the main result. Both groups are new to the model, so the drop from about 0.58 to about 0.05 comes from real people being different, not from the models memorizing users.

### 3. Each metric compared with chance

![Metrics vs chance](exports/figures/ground_truth/3_metrics_vs_chance.png)

The only signals above chance are women ranking men (Spearman 0.11 to 0.14) and precision@3 (11 to 17% above random). Telling likes from non-likes is exactly at chance (AUC 0.50). The error bars show variation across seeds only.

### 4. Ranking quality per rater

![Per-rater Spearman](exports/figures/ground_truth/4_per_rater_spearman.png)

Each dot is one rater. Results vary widely between raters, from −0.85 to 0.80, and with 29 raters the 95% interval for the mean (−0.07 to 0.17) includes zero. So the small signals in figure 3 may well be noise. Confirming them would need more raters.

### 5. Calibration

![Calibration](exports/figures/ground_truth/5_calibration.png)

The curve is flat: whether a pair falls in a high or a low prediction bin, the real average score is about the same, around 0.55. It also sits above the diagonal, because real people rate more generously than the synthetic agents. The models predict about 20 expected matches where the data shows 41.

### 6. What real people gave vs what the models predicted

![Score distributions](exports/figures/ground_truth/6_score_distribution.png)

Real ratings are spread across the whole scale and cluster around 6 to 8 out of 10. Predictions stay between 0.1 and 0.6 and never reach the range where real ratings cluster. The models learned the synthetic agents' habit of giving low scores.

### 7. How much of a real profile the model can read

![Vocabulary coverage](exports/figures/ground_truth/7_vocabulary_coverage.png)

This is a likely reason for the gap. Most real interests, jobs and clubs never appear in the synthetic profiles, so the model effectively ignores them. It is left with age, height, gender, `looking_for`, religion and major. Real people's free-text answers, such as "inpatient phlebotomist/tutor/ra" or "aisa (ai safety & alignment)", don't match the fixed lists the synthetic profiles were generated from.

## What this means

1. **Synthetic results don't carry over to real people.** The models learn to imitate the synthetic agents, and the agents don't rate the way real participants do. Real participants are more generous and their tastes differ.
2. **The evaluation set is small.** With 29 raters and 18 mutual likes, only large effects can be detected. Effects the size of the women-rating-men signal are within noise.
3. **Possible next steps:**
   - Match real profile values to the synthetic vocabulary, for example by grouping interests into categories or using text embeddings in place of exact-match one-hot features.
   - Calibrate the synthetic agents' scores to real people's score distribution.
   - Fine-tune on part of the real ratings and test on the other raters. This is no longer cold start, but it shows whether a small amount of real data helps.

## Caveats

- Real values the model never saw contribute nothing to its input. This includes blank religion and "interested in everyone" (3 participants). School is set to the one synthetic value, because the synthetic data never varies it.
- `participant_id`s are replaced with stand-in IDs inside the script. The outputs contain aggregate numbers only.
- `evaluation/ground-truth/` contains identifying profile text and is in `.gitignore`. Don't commit or share it.

## Reproduce

```
python scripts/evaluate_ground_truth.py          # 5 seeds, writes exports/ground_truth_evaluation.{json,_tables.md}
python scripts/plot_ground_truth_evaluation.py   # writes exports/figures/ground_truth/*.png
```

Or open `notebooks/evaluation_results.ipynb`, which builds the same graphs cell by cell. Run these with the Anaconda `python`, which has torch. The evaluation takes about 15 seconds.
