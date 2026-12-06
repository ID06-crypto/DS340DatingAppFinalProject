# Results: first training of the two-tower and two-tower + GNN models

*Updated 2026-12-05. This version adds metrics for ranking and calibration and fixes how the models handle new users. Reproduce it with `python scripts/train_first_models.py --seeds 5` (about 4 minutes). Numbers are the mean ± SD over 5 training seeds. The full tables are in `exports/results_first_training_tables.md`, including the validation users, the regularization search, and the small same-gender groups. Raw values for every seed are in `exports/results_first_training.json`. The Bayesian model (proposal 3) is not included in this round.*

## Setup

- **Data:** the `random-baseline-100k` ratings, which are 99,999 directed ratings (rater → target, score 0–1) among 2,000 synthetic users. The models see public profile fields only; `personas.db` is never opened.
- **Models:** `TwoTowerMatcher` (proposal 1) and `TwoTowerGNNMatcher` (proposal 2) from `matching_algorithms/matching_proposals.py`. Each one predicts **P(A → B) and P(B → A) as separate outputs**.
- **Two settings:**
  - **New users (cold start):** the README protocol from `exports/user_splits.json`. The models train on ratings among the 1,280 train users and are tested on ratings among the 400 test users, whom they have never seen.
  - **Known users (warm start):** ratings among train users only, with 20% of pairs held out. Both directions of a held-out pair are hidden together, and every user keeps other ratings in training.

## How success is measured

The app's job is to choose **whom to show each person**, so the headline metrics are about ranking and matches. Error per direction is reported alongside them, because minimizing it is the training goal. Every metric is computed separately for each direction of rating (man → woman, woman → man, and the two sides of each pair).

| Role | Metric | What it answers |
|---|---|---|
| **Ranking (headline)** | Within-rater Spearman and NDCG@3, per direction | Does the model order *each person's* candidates correctly? |
| **Matches (headline)** | Predicted vs observed expected matches; observed match chance of the top 10% of pairs by predicted match chance | Does it find mutual matches, and is its count of them right? |
| **Calibration** | ECE and slope (1 is ideal; below 1 means predictions are too extreme, above 1 too timid), for ratings and for match chance = score_AB × score_BA | Can the predicted probabilities be taken at face value? |
| **Error per direction** | RMSE, and within-rater RMSE (after removing each rater's own average) | How far off is each predicted rating? |
| Secondary | Pooled R², and Gaussian AIC/BIC on the training ratings | Kept for reference only (see Finding 5) |

## The fix for new users

The first training did poorly on new users (R² ≈ 0.03), for two reasons:

1. **Early stopping watched the wrong data.** It held out a random 10% of the *training ratings*, which come from the same users the model was learning. That rewarded memorizing individuals, whose interest and club combinations nearly identify them, so training ran for 100 to 160 epochs. **Fix:** stop on the held-out **validation users** instead. `AsymmetricScorer.fit` now takes an optional `val_ratings` argument for this.
2. **The GNN never practiced users with no ratings.** During training, every user had edges in the rating graph. New users have none, so the GNN met a situation it had never seen. **Fix:** a new option, `TrainConfig.cold_user_fraction`, drops all graph edges for a random share of users in each epoch, so the model learns to score users with no ratings too. It defaults to 0, which leaves existing behavior unchanged.

Regularization was then chosen by a small search scored on validation users only. The settings tried were weight decay, dropout, `min_count` (how many users must share an interest or club before it gets its own feature), and, for the GNN, the share of users treated as new. Both models chose **`min_count` = 10 and dropout 0.3**, and the GNN chose **half the users treated as new each epoch**. Raising `min_count` mattered most for both models, because merging rare interests and clubs takes away what the model was memorizing users by. Treating users as new was decisive for the GNN, cutting validation RMSE from 0.211 to 0.183. Weight decay made no difference.

These changes apply only to the new-user models. The known-user models still use the default settings, which suit that setting.

## Key results

### New users (cold start): test users

| | Global mean | Two-tower before fix | GNN before fix | **Two-tower** | **Two-tower + GNN** |
|---|---|---|---|---|---|
| **Within-rater Spearman**, man→woman / woman→man | 0.05 / 0.02 | 0.51 / 0.53 | 0.52 / 0.53 | 0.55 / 0.59 | **0.57 / 0.59** |
| **NDCG@3**, man→woman / woman→man | 0.61 / 0.59 | 0.83 / 0.83 | 0.83 / 0.83 | 0.85 / 0.83 | 0.85 / 0.83 |
| **Top 10% of pairs: observed match chance** (all pairs: 0.148) | 0.130 | 0.324 | 0.339 | 0.335 (2.3×) | 0.324 (2.2×) |
| **Expected matches**, predicted / observed | 14.8 / 21.2 | 18.6 / 21.2 | 11.9 / 21.2 | 17.0 / 21.2 | 17.6 / 21.2 |
| **Calibration slope**, ratings / match chance | – | 0.52 / 0.69 | 0.67 / 1.34 | **0.94 / 1.04** | **1.04 / 1.14** |
| **RMSE**, man→woman / woman→man | 0.243 / 0.229 | 0.239 / 0.226 | 0.227 / 0.215 | 0.181 / 0.181 | **0.179 / 0.178** |
| **Within-rater RMSE**, man→woman / woman→man | 0.183 / 0.172 | 0.170 / 0.159 | 0.157 / 0.147 | 0.137 / 0.133 | **0.135 / 0.132** |
| **Pairs rated both ways:** A→B / B→A RMSE | 0.245 / 0.244 | 0.211 / 0.212 | 0.204 / 0.229 | 0.183 / 0.195 | 0.184 / 0.191 |
| Pooled R² / within-rater R² | 0.00 / 0.00 | 0.03 / 0.15 | 0.12 / 0.27 | 0.41 / 0.42 | 0.43 / 0.43 |
| AIC (train) | −4,408 | 173,430 | 195,054 | 107,568 | 110,847 |

There are 3,965 test ratings and 143 pairs rated both ways (A is the man in mixed pairs). The global mean has no ranking, so its ranking numbers are what a random order gets.

### Known users (warm start): held-out pairs

| | Global mean | Rater + target mean | **Two-tower** | **Two-tower + GNN** |
|---|---|---|---|---|
| **Within-rater Spearman**, man→woman / woman→man | 0.05 / 0.06 | 0.23 / 0.24 | **0.74 / 0.73** | 0.71 / 0.71 |
| **NDCG@3**, man→woman / woman→man | 0.65 / 0.63 | 0.71 / 0.70 | **0.94 / 0.94** | 0.92 / 0.93 |
| **Top 10% of pairs: observed match chance** (all pairs: 0.131) | 0.119 | 0.341 | **0.378 (2.9×)** | 0.367 (2.8×) |
| **Expected matches**, predicted / observed | 24.3 / 30.8 | 25.9 / 30.8 | **31.0 / 30.8** | **31.0 / 30.8** |
| **Calibration slope**, ratings / match chance | – | 0.96 / 1.33 | 0.97 / 0.96 | 0.99 / 0.97 |
| **RMSE**, man→woman / woman→man | 0.235 / 0.222 | 0.197 / 0.177 | **0.099 / 0.095** | 0.106 / 0.102 |
| **Within-rater RMSE**, man→woman / woman→man | 0.183 / 0.163 | 0.180 / 0.161 | **0.089 / 0.086** | 0.094 / 0.091 |
| **Pairs rated both ways:** A→B / B→A RMSE | 0.233 / 0.219 | 0.194 / 0.179 | **0.097 / 0.097** | 0.108 / 0.105 |
| Asymmetry (A→B − B→A): correlation / sign right when \|Δ\| ≥ 0.2 | – | 0.62 / 87% | **0.84 / 97%** | 0.82 / 95% |
| Pooled R² / within-rater R² | 0.00 / 0.00 | 0.33 / 0.03 | 0.82 / 0.75 | 0.79 / 0.71 |

There are about 8,200 held-out ratings and about 235 pairs rated both ways.

## Findings

1. **The new-user problem is fixed, and both models gained across the board.**
   - **Error:** RMSE per direction fell from 0.239 and 0.226 to about 0.18 in both directions. Within-rater R² nearly tripled (0.15 → 0.42 for the two-tower model).
   - **Calibration:** predictions were too extreme before (slope 0.52) and are close to ideal now (0.94 to 1.04), so the predicted probabilities can be trusted.
   - **Ranking:** within-rater Spearman rose from about 0.52 to 0.55–0.59 in each direction.
   - **GNN:** it went from the weaker model for new users to the slightly stronger one, but the two are now within noise of each other.

2. **For new users, the models rank much better than they predict exact scores.** Within each rater's candidates, both models order people with Spearman about 0.57. The top 10% of pairs they pick have **2.2 to 2.3 times** the average observed match chance (about 0.33 vs 0.15). That gain is what matters for the app, and it held up even before the fix, when pooled R² was close to 0.

3. **The two directions are predicted about equally well.** For new users, man→woman and woman→man errors are both 0.18. For known users they are 0.099 and 0.095. Neither model favors one side. With known users, the models also capture how A's liking differs from B's: the asymmetry correlation is 0.84, and the direction of a large gap is right 97% of the time. With new users, the asymmetry is only weakly captured (correlation about 0.3), and the models predict gaps about half as large as the observed ones (0.09 vs 0.17).

4. **For known users, the plain two-tower model is best, and the GNN adds nothing.** The two-tower model has within-rater Spearman 0.74, NDCG@3 0.94, and 2.9× match lift, and its expected matches are almost exact (31.0 vs 30.8). The GNN is slightly behind on every metric. For new users the two models are tied. The graph doesn't pay off yet, so the GNN's extra complexity isn't justified by these results.

5. **Pooled R² and AIC would have misled us.** The rater + target mean baseline reaches a pooled R² of 0.33 on known users, but its within-rater R² is only 0.03 and its within-rater Spearman 0.23. Nearly all of its R² comes from knowing who is generous, which doesn't help choose between candidates. AIC prefers that baseline in every setting, because the networks have 73,000 to 142,000 weights and the penalty swamps the fit. Between comparable networks, AIC agrees with the other metrics: the fixed models have lower AIC than the first training.

## Caveats

- **The test users have now been used twice:** once in the first training and once here. Every choice in this round was made on validation users only. Still, the test set should be retired as a final, one-time check, or a fresh test set should be built (see the next steps).
- **Validation numbers for the new models are optimistic.** Validation users were used for both early stopping and the search, so judge the models by the test-user numbers above.
- **Expected matches are under-predicted for new users** (17.0 to 17.6 vs 21.2, about 0.8×). Calibration is good on average, so part of the gap is probably the small sample: the 143 test pairs rated both ways happen to be more generous than average, and even the global mean predicts only 0.70× of the observed count. More pairs are needed to tell.
- **Offline metrics only cover pairs that someone rated.** Whether the models produce more matches than random when they choose who to show can only be tested in a live simulation (`run_simulation`, then expected matches per 1,000 ratings vs the random baseline's 4.14). That needs the Jev API and wasn't run.
- **The matchers don't use the fix yet.** `TwoTowerMatcher` and `TwoTowerGNNMatcher` still train with the defaults. To use the fix in the app or a simulation, pass the chosen config and validation users when they train.
- **Code status.** `matching_proposals.py` can't be imported normally right now, because `store.py` imports `LIVE_RUN_ID`, which `models.py` (with its uncommitted changes) doesn't define. The training script works around this. That import error, together with packages missing from this environment, also stops the test suite from collecting, and no existing test covers the two-tower code.

## Suggested next steps

1. Run a live simulation with the fixed two-tower model as the matcher, using the chosen config, and compare expected matches per 1,000 ratings against the random baseline's 4.14. This is the real test of success.
2. Rate more pairs of test users in both directions (`scripts/build_test_pairs.py`, or a fresh split) to tighten the match and asymmetry numbers and replace the twice-used test set.
3. Train the Bayesian model (proposal 3) and evaluate it with the same script and metrics.
4. Before investing further in the GNN, test whether it helps users who have only a few ratings (for example 5 to 10), between the two settings measured here.
