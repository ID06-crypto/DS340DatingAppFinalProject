"""Train the two-tower and two-tower + GNN models on the synthetic ratings and evaluate them.

    python scripts/train_first_models.py              # 5 seeds, writes the results below
    python scripts/train_first_models.py --seeds 1    # quick run

Trains on the random-baseline-100k ratings. Every metric is computed for each direction of
rating (who rates whom) separately, since how much A likes B can differ from how much B
likes A. Two evaluation settings:

  cold start: the project's fixed user split (exports/user_splits.json). Train on ratings
              between train users and test on ratings between test users, who were never
              seen in training. This is the README protocol.
  warm start: only ratings between train users, split by pair (both directions of a pair
              go to the same side). Every test user has other ratings in training.

New users (cold start): the first training stopped early on a random share of the training
ratings, which come from the same users, so it rewarded memorizing them. Here the cold-start
models stop early on the validation users instead, with regularization chosen by a small
search scored on validation users. The first-training models are kept for comparison.

Metrics, by what they answer:
  error per direction  RMSE, and RMSE after removing each rater's average (within-rater),
                       which ignores how generous a rater is and keeps what decides a ranking
  ranking              within-rater Spearman, NDCG@3, top-3 lift: does the model order each
                       person's candidates correctly?
  calibration          ECE and slope (1 is ideal; under 1 means predictions are too extreme)
                       for ratings and for match chance = score_AB * score_BA
  matches              predicted vs observed expected matches, and the observed match chance
                       of the pairs the model ranks highest
  secondary            pooled R^2, and Gaussian AIC/BIC on the training ratings

Reads data/main.db read-only and never opens personas.db. Writes
exports/results_first_training.json and exports/results_first_training_tables.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sqlite3
import sys
import time
import types
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# matching_proposals imports the app's Matcher classes, which pull in store.py. Only the
# model code is used here, so stub that import if the app modules don't load.
try:
    import matching  # noqa: F401
except Exception:
    stub = types.ModuleType("matching")
    stub.Matcher, stub.PublicView, stub.is_compatible = object, object, None
    sys.modules["matching"] = stub

from matching_algorithms import matching_proposals as mp  # noqa: E402
from models import PublicProfile  # noqa: E402

MAIN_DB = ROOT / "data" / "main.db"
SPLITS = ROOT / "exports" / "user_splits.json"
RUN_ID = "random-baseline-100k"
PLURAL = {"man": "men", "woman": "women"}
EPS = 1e-6
MIN_RATER = 5  # A rater needs this many held-out ratings for the within-rater metrics.
TOP_K = 3

# Regularization searched for new users, scored on validation users only.
GRID = {"weight_decay": (1e-4, 1e-2, 1e-1), "dropout": (0.1, 0.3), "min_count": (2, 10)}
GNN_GRID = {"cold_user_fraction": (0.0, 0.5, 0.8)}  # GNN only: users treated as new each epoch.
GRID_SEEDS = 2


# Data


class TrainingProfile(PublicProfile):
    """A profile plus who they're interested in, which these models use as a feature."""

    interested_in: Literal["men", "women"]


def load_profiles() -> list[TrainingProfile]:
    conn = sqlite3.connect(f"file:{MAIN_DB}?mode=ro", uri=True)
    rows = conn.execute(
        "select p.user_id, name, age, height_cm, religion, school, major, job, interests, clubs,"
        " p.gender, looking_for, pr.gender from profiles p join preferences pr using (user_id)"
    ).fetchall()
    conn.close()
    return [
        TrainingProfile(
            user_id=r[0], name=r[1], age=r[2], height_cm=r[3], religion=r[4], school=r[5], major=r[6],
            job=r[7], interests=json.loads(r[8]), clubs=json.loads(r[9]), gender=r[10],
            interested_in=PLURAL[r[12]], looking_for=r[11],
        )
        for r in rows
    ]


def load_ratings() -> list[mp.Triple]:
    conn = sqlite3.connect(f"file:{MAIN_DB}?mode=ro", uri=True)
    rows = conn.execute(
        "select rater_id, target_id, score from ratings where run_id = ? order by step", (RUN_ID,)
    ).fetchall()
    conn.close()
    seen, out = set(), []
    for a, b, s in rows:  # A pair rated twice keeps its first rating, as in evaluation.py.
        if (a, b) not in seen:
            seen.add((a, b))
            out.append((a, b, float(s)))
    return out


# Metrics


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / sst) if sst > 0 else float("nan")


def _ndcg(y: np.ndarray, p: np.ndarray, k: int) -> float:
    order = np.argsort(-p, kind="stable")[:k]
    disc = 1 / np.log2(np.arange(2, len(order) + 2))
    ideal = (np.sort(y)[::-1][: len(order)] * disc).sum()
    return float((y[order] * disc).sum() / ideal) if ideal > 0 else float("nan")


def calibration(y: np.ndarray, p: np.ndarray, bins: int) -> dict:
    """ECE over equal-count bins of the prediction, and the slope of observed on predicted."""
    order = np.argsort(p, kind="stable")
    curve, ece = [], 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            mp_, my = float(p[chunk].mean()), float(y[chunk].mean())
            curve.append([mp_, my, len(chunk)])
            ece += len(chunk) / len(y) * abs(mp_ - my)
    slope = float(np.cov(p, y)[0, 1] / p.var(ddof=1)) if p.std() > 0 else float("nan")
    return {"ece": ece, "slope": slope, "curve": curve}


def stats(y: np.ndarray, p: np.ndarray, raters: np.ndarray) -> dict:
    """Error, within-rater error and ranking, and calibration for one set of ratings."""
    out = {
        "n": int(len(y)),
        "rmse": float(np.sqrt(((y - p) ** 2).mean())),
        "mae": float(np.abs(y - p).mean()),
        "r2": _r2(y, p),
        "spearman": mp._corr(mp._rank(p), mp._rank(y)),
        "mean_obs": float(y.mean()),
        "mean_pred": float(p.mean()),
    }
    cal = calibration(y, p, 10)
    out["ece"], out["calibration_slope"] = cal["ece"], cal["slope"]

    by_rater: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(raters):
        by_rater[r].append(i)
    yc, pc, sp, nd, lift = [], [], [], [], []
    for idx in by_rater.values():
        if len(idx) < MIN_RATER:
            continue
        idx = np.array(idx)
        yr, pr = y[idx], p[idx]
        yc.append(yr - yr.mean())
        pc.append(pr - pr.mean())
        sp.append(mp._corr(mp._rank(pr), mp._rank(yr)))
        nd.append(_ndcg(yr, pr, TOP_K))
        top = np.argsort(-pr, kind="stable")[:TOP_K]
        lift.append(yr[top].mean() / max(yr.mean(), EPS))
    if yc:
        yc, pc = np.concatenate(yc), np.concatenate(pc)
        out["within"] = {
            "raters": len(sp),
            "centered_rmse": float(np.sqrt(((yc - pc) ** 2).mean())),
            "within_r2": float(1 - ((yc - pc) ** 2).sum() / max((yc**2).sum(), EPS)),
            "spearman": float(np.nanmean(sp)) if not np.all(np.isnan(sp)) else float("nan"),
            f"ndcg@{TOP_K}": float(np.nanmean(nd)),
            f"top{TOP_K}_lift": float(np.mean(lift)),
        }
    return out


def evaluate(test: list[mp.Triple], pred: np.ndarray, gender: dict[str, str]) -> dict:
    y = np.array([s for _, _, s in test])
    p = np.clip(np.asarray(pred, dtype=float), EPS, 1 - EPS)
    raters = np.array([a for a, _, _ in test])
    out: dict = {"overall": stats(y, p, raters)}

    # Each direction of rating separately: who is rating whom.
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (a, b, _) in enumerate(test):
        groups[f"{gender[a]}->{gender[b]}"].append(i)
    out["by_direction"] = {k: stats(y[idx], p[idx], raters[idx]) for k, idx in sorted(groups.items()) if len(idx) >= 20}

    # Pairs rated both ways: error of A->B and B->A, the asymmetry, and matches.
    where = {(a, b): i for i, (a, b, _) in enumerate(test)}
    pairs = []
    for (a, b), i in where.items():
        j = where.get((b, a))
        if j is None:
            continue
        # Orient each pair the same way: man -> woman for mixed pairs, else by id.
        if (gender[a] != gender[b] and gender[a] == "man") or (gender[a] == gender[b] and a < b):
            pairs.append((i, j))
    out["two_way_pairs"] = len(pairs)
    if len(pairs) >= 10:
        i, j = np.array(pairs).T
        d_obs, d_pred = y[i] - y[j], p[i] - p[j]
        big = np.abs(d_obs) >= 0.2
        out["pair_directions"] = {
            "A->B_rmse": float(np.sqrt(((y[i] - p[i]) ** 2).mean())),
            "B->A_rmse": float(np.sqrt(((y[j] - p[j]) ** 2).mean())),
            "observed_mean_abs_asymmetry": float(np.abs(d_obs).mean()),
            "predicted_mean_abs_asymmetry": float(np.abs(d_pred).mean()),
            "asymmetry_corr": mp._corr(d_pred, d_obs),
            "asymmetry_rmse": float(np.sqrt(((d_obs - d_pred) ** 2).mean())),
            "asymmetry_sign_agreement": float((np.sign(d_obs[big]) == np.sign(d_pred[big])).mean()) if big.any() else float("nan"),
        }
        m_obs, m_pred = y[i] * y[j], p[i] * p[j]
        top = np.argsort(-m_pred, kind="stable")[: max(1, len(pairs) // 10)]
        cal = calibration(m_obs, m_pred, 5)
        out["matches"] = {
            "pairs": len(pairs),
            "observed": float(m_obs.sum()),
            "predicted": float(m_pred.sum()),
            "predicted_over_observed": float(m_pred.sum() / max(m_obs.sum(), EPS)),
            "match_ece": cal["ece"],
            "match_calibration_slope": cal["slope"],
            "match_spearman": mp._corr(mp._rank(m_pred), mp._rank(m_obs)),
            "top10pct_observed_match_chance": float(m_obs[top].mean()),
            "mean_observed_match_chance": float(m_obs.mean()),
            "top10pct_lift": float(m_obs[top].mean() / max(m_obs.mean(), EPS)),
        }
    return out


def gaussian_ic(y: np.ndarray, p: np.ndarray, k: int) -> dict[str, float]:
    """AIC and BIC with a Gaussian likelihood on the rating residuals. k counts sigma too."""
    n = len(y)
    sigma2 = max(((y - p) ** 2).mean(), EPS)
    loglik = -n / 2 * (math.log(2 * math.pi * sigma2) + 1)
    return {"n": n, "k": k, "loglik": loglik, "aic": 2 * k - 2 * loglik, "bic": k * math.log(n) - 2 * loglik,
            "train_rmse": math.sqrt(sigma2), "train_r2": _r2(y, p)}


def policy_forecast(scorer: mp.AsymmetricScorer, users: list[PublicProfile], k: int = 10) -> dict[str, float]:
    """Model-predicted match chance of each user's top-k candidates vs a random candidate.

    Over every compatible pair of these users, rated or not. It's the model's own forecast,
    so it can only be checked by having the simulated users rate those pairs.
    """
    like = scorer.like_matrix()
    idx = np.array([scorer.index[u.user_id] for u in users])
    sub = like[np.ix_(idx, idx)]
    mutual = sub * sub.T
    gender = np.array([PLURAL[u.gender] for u in users])
    wants = np.array([u.interested_in for u in users])
    ok = (wants[:, None] == gender[None, :]) & (wants[None, :] == gender[:, None])
    np.fill_diagonal(ok, False)
    top, rand = [], []
    for r in range(len(users)):
        cand = np.flatnonzero(ok[r])
        if len(cand) >= k:
            m = mutual[r, cand]
            top.append(np.sort(m)[-k:].mean())
            rand.append(m.mean())
    return {"users": len(top), "compatible_pairs": int(ok.sum() // 2),
            "predicted_total_expected_matches": float(mutual[np.triu(ok, 1)].sum()),
            f"top{k}_mean_match_chance": float(np.mean(top)), "random_mean_match_chance": float(np.mean(rand)),
            f"top{k}_lift": float(np.mean(top) / np.mean(rand))}


# Training


def n_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def tune_for_new_users(profiles, train, val, gender) -> tuple[dict, list[dict]]:
    """Pick each model's regularization by validation-user RMSE, stopping on validation users."""
    y = np.array([s for *_, s in val])
    pairs = [(a, b) for a, b, _ in val]
    rows, best = [], {}
    for use_gnn in (False, True):
        name = "two-tower-gnn" if use_gnn else "two-tower"
        grid = {**GRID, **GNN_GRID} if use_gnn else GRID
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid, values))
            res = []
            for seed in range(GRID_SEEDS):
                cfg = replace(mp.TrainConfig(), seed=seed, **params)
                sc = mp.AsymmetricScorer(profiles, cfg, use_gnn=use_gnn).fit(train, val_ratings=val)
                p = np.clip(sc.predict(pairs), EPS, 1 - EPS)
                s = stats(y, p, np.array([a for a, _, _ in val]))
                res.append((s["rmse"], s["within"]["spearman"], s["calibration_slope"], len(sc.history)))
            rmse, sp, slope, ep = np.mean(res, axis=0)
            row = {"model": name, **params, "val_rmse": rmse, "val_within_spearman": sp, "val_slope": slope, "epochs": ep}
            rows.append(row)
            print(f"  tune {name} {params}: val RMSE {rmse:.4f}, within-rater Spearman {sp:.3f}, slope {slope:.2f}, {ep:.0f} epochs", flush=True)
            if name not in best or rmse < best[name]["val_rmse"]:
                best[name] = row
    return {k: {p: v[p] for p in [*GRID, *GNN_GRID] if p in v} for k, v in best.items()}, rows


def run_setting(name, profiles, train, evals, gender, seed, models, forecast_users=None) -> dict:
    """models: {label: (use_gnn, config overrides, validation ratings for early stopping or None)}."""
    out: dict = {}
    y_train = np.array([s for _, _, s in train])
    train_pairs = [(a, b) for a, b, _ in train]

    g = float(y_train.mean())
    bias = mp._bias_baseline(train)
    k_bias = 1 + len({a for a, _, _ in train}) + len({b for _, b, _ in train})
    for bname, fn, k in (("global-mean", lambda pairs: np.full(len(pairs), g), 1), ("rater+target-mean", bias, k_bias)):
        res = {"info_criteria": gaussian_ic(y_train, np.asarray(fn(train_pairs), dtype=float), k + 1)}
        for split, test in evals.items():
            res[split] = evaluate(test, np.asarray(fn([(a, b) for a, b, _ in test]), dtype=float), gender)
        out[bname] = res

    for label, (use_gnn, overrides, val) in models.items():
        start = time.perf_counter()
        cfg = replace(mp.TrainConfig(), seed=seed, **overrides)
        scorer = mp.AsymmetricScorer(profiles, cfg, use_gnn=use_gnn).fit(train, val_ratings=val)
        res = {"info_criteria": gaussian_ic(y_train, scorer.predict(train_pairs), n_params(scorer.model) + 1),
               "epochs": len(scorer.history), "train_seconds": time.perf_counter() - start}
        for split, test in evals.items():
            res[split] = evaluate(test, scorer.predict([(a, b) for a, b, _ in test]), gender)
        if forecast_users and val is not None:
            res["policy_forecast"] = policy_forecast(scorer, forecast_users)
        out[label] = res
        print(f"  [{name} seed {seed}] {label}: {res['epochs']} epochs, "
              + ", ".join(f"{s} RMSE {res[s]['overall']['rmse']:.4f} within-Spearman {res[s]['overall']['within']['spearman']:.3f}"
                          for s in evals), flush=True)
    return out


def mean_sd(values: list) -> object:
    """Average nested results over seeds, as {"mean", "sd"} at each numeric leaf."""
    first = values[0]
    if isinstance(first, dict):
        return {k: mean_sd([v[k] for v in values if k in v]) for k in first}
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        arr = np.array(values, dtype=float)
        if np.all(np.isnan(arr)):
            return {"mean": float("nan"), "sd": 0.0}
        return {"mean": float(np.nanmean(arr)), "sd": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0}
    return first


# Report tables


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def fmt(cell, digits=3) -> str:
    if cell is None:
        return "–"
    m, s = cell["mean"], cell["sd"]
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "–"
    if abs(m) >= 1000:
        return f"{m:,.0f}" + (f" ± {s:,.0f}" if s else "")
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if s and s >= 0.5 * 10**-digits else "")


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


DIRS = ("man->woman", "woman->man")


def tables(s: dict, split: str, models: list[str]) -> str:
    d = lambda m, direction, *path: _get(s, m, split, "by_direction", direction, *path)  # noqa: E731
    o = lambda m, *path: _get(s, m, split, *path)  # noqa: E731
    out = ["**Ranking within each rater, per direction** (global mean = a random order):\n", table(
        ["Model"] + [f"{x} Spearman" for x in DIRS] + [f"{x} NDCG@3" for x in DIRS] + ["Top-3 lift (all)"],
        [[m] + [fmt(d(m, x, "within", "spearman")) for x in DIRS] + [fmt(d(m, x, "within", "ndcg@3")) for x in DIRS]
         + [fmt(o(m, "overall", "within", "top3_lift"))] for m in models])]
    out += ["\n**Error per direction** (within-rater = after removing each rater's average):\n", table(
        ["Model"] + [f"{x} RMSE" for x in DIRS] + [f"{x} within-rater RMSE" for x in DIRS] + ["Within-rater R² (all)", "Pooled R² (all)"],
        [[m] + [fmt(d(m, x, "rmse")) for x in DIRS] + [fmt(d(m, x, "within", "centered_rmse")) for x in DIRS]
         + [fmt(o(m, "overall", "within", "within_r2")), fmt(o(m, "overall", "r2"))] for m in models])]
    n_pairs = _get(s, models[-1], split, "two_way_pairs")
    out += [f"\n**Calibration and matches** ({fmt(n_pairs, 0)} pairs rated both ways; slope 1 is ideal, under 1 means too extreme):\n", table(
        ["Model", "Rating ECE", "Rating slope", "Match ECE", "Match slope", "Expected matches pred / obs", "Match-chance Spearman", "Top-10% observed match chance (mean)", "Top-10% lift"],
        [[m, fmt(o(m, "overall", "ece")), fmt(o(m, "overall", "calibration_slope"), 2),
          fmt(o(m, "matches", "match_ece")), fmt(o(m, "matches", "match_calibration_slope"), 2),
          f"{fmt(o(m, 'matches', 'predicted'), 1)} / {fmt(o(m, 'matches', 'observed'), 1)}",
          fmt(o(m, "matches", "match_spearman")),
          f"{fmt(o(m, 'matches', 'top10pct_observed_match_chance'))} ({fmt(o(m, 'matches', 'mean_observed_match_chance'))})",
          fmt(o(m, "matches", "top10pct_lift"), 2)] for m in models])]
    out += ["\n**The two directions of the same pair** (A = the man in mixed pairs):\n", table(
        ["Model", "A→B RMSE", "B→A RMSE", "Asymmetry corr.", "Asymmetry sign right (|Δ| ≥ 0.2)", "Pred. mean |Δ| (obs.)"],
        [[m, fmt(o(m, "pair_directions", "A->B_rmse")), fmt(o(m, "pair_directions", "B->A_rmse")),
          fmt(o(m, "pair_directions", "asymmetry_corr")), fmt(o(m, "pair_directions", "asymmetry_sign_agreement")),
          f"{fmt(o(m, 'pair_directions', 'predicted_mean_abs_asymmetry'))} ({fmt(o(m, 'pair_directions', 'observed_mean_abs_asymmetry'))})"]
         for m in models])]
    return "\n".join(out)


def ic_table(s: dict, models: list[str]) -> str:
    return table(
        ["Model", "Parameters k", "Train n", "Train RMSE", "Train R²", "AIC", "BIC", "Epochs"],
        [[m, fmt(_get(s, m, "info_criteria", "k"), 0), fmt(_get(s, m, "info_criteria", "n"), 0),
          fmt(_get(s, m, "info_criteria", "train_rmse")), fmt(_get(s, m, "info_criteria", "train_r2")),
          fmt(_get(s, m, "info_criteria", "aic"), 0), fmt(_get(s, m, "info_criteria", "bic"), 0),
          fmt(_get(s, m, "epochs"), 1)] for m in models])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(8)

    profiles = load_profiles()
    gender = {p.user_id: p.gender for p in profiles}
    ratings = load_ratings()
    splits = json.loads(SPLITS.read_text())
    within = lambda split: [r for r in ratings if splits[r[0]] == split and splits[r[1]] == split]  # noqa: E731
    cold_train, cold_val, cold_test = within("train"), within("validation"), within("test")
    test_users = [p for p in profiles if splits[p.user_id] == "test"]
    print(f"{len(profiles)} profiles, {len(ratings)} ratings; cold start: train {len(cold_train)}, "
          f"validation {len(cold_val)}, test {len(cold_test)}")

    print("Choosing regularization for new users on the validation users:")
    chosen, grid_rows = tune_for_new_users(profiles, cold_train, cold_val, gender)
    print("Chosen:", chosen)

    cold_models = {
        "two-tower (first training)": (False, {}, None),
        "two-tower-gnn (first training)": (True, {}, None),
        "two-tower": (False, chosen["two-tower"], cold_val),
        "two-tower-gnn": (True, chosen["two-tower-gnn"], cold_val),
    }
    warm_models = {"two-tower": (False, {}, None), "two-tower-gnn": (True, {}, None)}

    runs = {"cold_start": [], "warm_start": []}
    for seed in range(args.seeds):
        runs["cold_start"].append(run_setting(
            "cold", profiles, cold_train, {"validation": cold_val, "test": cold_test}, gender, seed, cold_models, test_users))
        warm_train, warm_test = mp.split_by_pair(cold_train, 0.2, seed)
        runs["warm_start"].append(run_setting("warm", profiles, warm_train, {"test": warm_test}, gender, seed, warm_models))

    agg = {k: mean_sd(v) for k, v in runs.items()}
    data = {
        "ratings_run": RUN_ID, "seeds": args.seeds,
        "sizes": {"profiles": len(profiles), "ratings": len(ratings), "cold_train": len(cold_train),
                  "cold_validation": len(cold_val), "cold_test": len(cold_test),
                  "warm_train": len(warm_train), "warm_test": len(warm_test)},
        "default_config": mp.TrainConfig().__dict__, "new_user_tuning": {"grid": {**GRID, **GNN_GRID}, "chosen": chosen, "rows": grid_rows},
        "aggregate": agg, "per_seed": runs,
    }
    (ROOT / "exports" / "results_first_training.json").write_text(json.dumps(data, indent=1))

    cold = ["global-mean", *cold_models]
    warm = ["global-mean", "rater+target-mean", *warm_models]
    grid_table = table(
        ["Model", "Weight decay", "Dropout", "Min count", "Users treated as new", "Val RMSE", "Val within-rater Spearman", "Val slope", "Epochs"],
        [[r["model"], f"{r['weight_decay']:g}", f"{r['dropout']:g}", str(r["min_count"]), f"{r['cold_user_fraction']:g}" if "cold_user_fraction" in r else "–", f"{r['val_rmse']:.4f}",
          f"{r['val_within_spearman']:.3f}", f"{r['val_slope']:.2f}", f"{r['epochs']:.0f}"]
         for r in sorted(grid_rows, key=lambda r: (r["model"], r["val_rmse"]))])
    md = [
        "## Cold start: unseen test users (README protocol)\n",
        "### Regularization search on validation users (early stopping on validation users)\n", grid_table,
        "\n### Test users\n", tables(agg["cold_start"], "test", cold),
        "\n### Validation users (used for early stopping and the search, so optimistic for the new models)\n",
        tables(agg["cold_start"], "validation", cold),
        "\n### Fit on training ratings (secondary)\n", ic_table(agg["cold_start"], cold),
        "\n### Model forecast for test users (all compatible pairs, unrated)\n",
        table(["Model", "Compatible pairs", "Predicted expected matches", "Top-10 mean match chance", "Random mean match chance", "Top-10 lift"],
              [[m, fmt(_get(agg, "cold_start", m, "policy_forecast", "compatible_pairs"), 0),
                fmt(_get(agg, "cold_start", m, "policy_forecast", "predicted_total_expected_matches"), 1),
                fmt(_get(agg, "cold_start", m, "policy_forecast", "top10_mean_match_chance")),
                fmt(_get(agg, "cold_start", m, "policy_forecast", "random_mean_match_chance")),
                fmt(_get(agg, "cold_start", m, "policy_forecast", "top10_lift"), 2)] for m in ("two-tower", "two-tower-gnn")]),
        "\n## Warm start: held-out pairs among training users\n",
        tables(agg["warm_start"], "test", warm),
        "\n### Fit on training ratings (secondary)\n", ic_table(agg["warm_start"], warm),
    ]
    (ROOT / "exports" / "results_first_training_tables.md").write_text("\n".join(md) + "\n")
    print("Wrote exports/results_first_training.json and exports/results_first_training_tables.md")


if __name__ == "__main__":
    main()
