"""Evaluate the two-tower models on the live study's ground truth (evaluation/ground-truth).

    python scripts/evaluate_ground_truth.py              # 5 seeds
    python scripts/evaluate_ground_truth.py --seeds 1    # quick run

The models are trained exactly as in the cold-start setting of train_first_models.py: on the
synthetic random-baseline-100k ratings between train users, stopping early on the
validation users, with the regularization that search chose (read from
exports/results_first_training.json). No real rating is used for training, early stopping,
or as a GNN message, so every real participant is a new user to the model.

Which ratings are scored: only compatible ones, where the target's gender is one the rater
asked to be shown. The app never shows anyone else, and the synthetic training data has no
other pairs, so the rest would mostly test whether a model can spot the wrong gender.

How real profiles are fed to a model trained on synthetic ones:
  ids         participant_id is a hash, not a UUID4, so each gets a stand-in UUID4 derived
              from it. Names aren't in the export and the models never read them.
  text fields school, major, job, and religion are lowercased, as in the synthetic data.
  school      every synthetic user has the same school, so the model can't have learned
              anything from it. Real users get that same value rather than a value it has
              never seen.
  interested_in  "men" or "women", as in training. Someone interested in everyone gets
              "everyone", which the model has never seen and so treats as unknown.
  unknown values  a value outside the model's vocabulary goes to the field's "other" slot.
              Where no training user ever used that slot, its weights were never trained,
              so it's set to zero instead: the field then contributes nothing.
The share of real values the model knows is reported per field.

Baseline: the mean synthetic training rating for every pair, with ties broken at random.
That's the error of predicting nothing, and the ranking of a random order, which is what
CompatibleRandomMatcher does.

Reads evaluation/ground-truth/ and data/main.db read-only, never opens personas.db, and
writes only aggregate metrics, with no participant ids, to
exports/ground_truth_evaluation.json and exports/ground_truth_evaluation_tables.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import uuid
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import train_first_models as tfm  # noqa: E402  (also stubs the app imports if needed)

mp = tfm.mp

TRUTH = ROOT / "evaluation" / "ground-truth"
CHOSEN = ROOT / "exports" / "results_first_training.json"
OUT_JSON = ROOT / "exports" / "ground_truth_evaluation.json"
OUT_MD = ROOT / "exports" / "ground_truth_evaluation_tables.md"
SPLIT = "ground_truth"
LIKED = 0.6667  # 7.0 on the 1 to 10 scale, as in the export's README.
TOP_K = tfm.TOP_K
TEXT_FIELDS = ("major", "job", "religion")


class GroundTruthProfile(tfm.PublicProfile):
    """A real participant's profile, in the form the models were trained on."""

    interested_in: str  # "men", "women", or "everyone".


# Loading the ground truth


def stand_in_id(participant_id: str) -> str:
    """A UUID4 derived from the participant id, so a profile passes PublicProfile's check."""
    return str(uuid.UUID(bytes=hashlib.sha256(participant_id.encode()).digest()[:16], version=4))


def _list(field: str) -> list[str]:
    return [v.strip() for v in field.split(";") if v.strip()]


def load_truth(school: str) -> tuple[list[GroundTruthProfile], list[mp.Triple], dict]:
    """Real profiles and compatible ratings, by stand-in id, and counts for the report."""
    with open(TRUTH / "profiles.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {r["participant_id"]: stand_in_id(r["participant_id"]) for r in rows}
    if len(set(ids.values())) != len(ids):
        raise SystemExit("two participants got the same stand-in id")

    profiles, wants = [], {}
    for r in rows:
        genders = set(_list(r["interested_in"]))
        wants[ids[r["participant_id"]]] = genders
        profiles.append(GroundTruthProfile(
            user_id=ids[r["participant_id"]], name="participant", age=int(r["age"]),
            height_cm=int(r["height_cm"]), school=school, interests=_list(r["interests"]),
            clubs=_list(r["clubs"]), gender=r["gender"], looking_for=r["looking_for"],
            interested_in=tfm.PLURAL.get(next(iter(genders)), next(iter(genders))) if len(genders) == 1 else "everyone",
            **{f: r[f].strip().lower() or None for f in TEXT_FIELDS},
        ))
    gender = {p.user_id: p.gender for p in profiles}

    with open(TRUTH / "scores.csv", newline="") as f:
        scores = [(ids[r["rater_id"]], ids[r["target_id"]], float(r["score"])) for r in csv.DictReader(f)]
    compatible = [(a, b, s) for a, b, s in scores if gender[b] in wants[a]]
    counts = {"participants": len(profiles), "ratings": len(scores), "compatible_ratings": len(compatible),
              "raters": len({a for a, _, _ in compatible}), "interested_in_everyone": sum(len(w) > 1 for w in wants.values())}
    return profiles, compatible, counts


# Scoring new users


def other_slots(featurizer: mp.ProfileFeaturizer) -> dict[str, int]:
    """Column of each field's "other" slot, following ProfileFeaturizer's layout."""
    out, offset = {}, len(mp._NUMERIC)
    for field in mp._CATEGORICAL + mp._MULTI:
        out[field] = offset + len(featurizer.vocab[field])
        offset += len(featurizer.vocab[field]) + 1
    return out


def featurize_new(scorer: mp.AsymmetricScorer, profiles: list, trained_rows: np.ndarray) -> torch.Tensor:
    """Features for users the model has never seen, zeroing "other" slots training never used."""
    x = scorer.featurizer.transform(profiles)
    trained_x = scorer.x.numpy()[trained_rows]
    for col in other_slots(scorer.featurizer).values():
        if not trained_x[:, col].any():
            x[:, col] = 0.0
    return torch.from_numpy(x)


def coverage(featurizer: mp.ProfileFeaturizer, profiles: list) -> dict[str, float]:
    """Share of the real users' values, per field, that are in the model's vocabulary."""
    out = {}
    for field in mp._CATEGORICAL + mp._MULTI:
        values = [v for p in profiles for v in mp._values(p, field) if v is not None]
        out[field] = sum(v in featurizer.vocab[field] for v in values) / max(len(values), 1)
    return out


@torch.no_grad()
def predict_new(scorer: mp.AsymmetricScorer, x_new: torch.Tensor, ids: list[str], pairs: list[tuple[str, str]]) -> np.ndarray:
    """P(rater -> target) between new users, as extra nodes with no ratings in the graph.

    The GNN keeps its synthetic training graph. The new users have no edges in it, which
    is the case cold_user_fraction trained it for.
    """
    n = len(scorer.ids)
    x = torch.cat([scorer.x, x_new])
    graph = scorer.graph
    if graph is not None:
        graph = replace(graph, n_nodes=n + len(ids))
    emb = scorer.model.embed(x, graph)
    where = {user_id: n + i for i, user_id in enumerate(ids)}
    src = torch.tensor([where[a] for a, _ in pairs], dtype=torch.long)
    dst = torch.tensor([where[b] for _, b in pairs], dtype=torch.long)
    return torch.sigmoid(scorer.model.pair_logits(emb, src, dst)).numpy()


# Metrics on top of train_first_models.evaluate


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = np.empty(len(p))
    order = np.argsort(p, kind="stable")
    sorted_p = p[order]
    i = 0
    while i < len(p):  # Average ranks over ties.
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def liked_metrics(test: list[mp.Triple], pred: np.ndarray) -> dict:
    """Likes (score >= LIKED): AUC, precision@k per rater, and mutual likes among top pairs."""
    y = np.array([s >= LIKED for _, _, s in test], dtype=float)
    p = np.asarray(pred, dtype=float)
    by_rater: dict[str, list[int]] = defaultdict(list)
    for i, (a, _, _) in enumerate(test):
        by_rater[a].append(i)
    prec, base = [], []
    for idx in by_rater.values():
        if len(idx) < tfm.MIN_RATER:
            continue
        idx = np.array(idx)
        top = idx[np.argsort(-p[idx], kind="stable")[:TOP_K]]
        prec.append(y[top].mean())
        base.append(y[idx].mean())
    out = {"liked_share": float(y.mean()), "liked_auc": _auc(y, p),
           f"precision@{TOP_K}": float(np.mean(prec)), f"precision@{TOP_K}_random": float(np.mean(base)),
           f"precision@{TOP_K}_lift": float(np.mean(prec) / max(np.mean(base), tfm.EPS))}

    where = {(a, b): i for i, (a, b, _) in enumerate(test)}
    pairs = [(i, where[(b, a)]) for (a, b), i in where.items() if a < b and (b, a) in where]
    if pairs:
        i, j = np.array(pairs).T
        mutual, m_pred = y[i] * y[j], p[i] * p[j]
        top = np.argsort(-m_pred, kind="stable")[: max(1, len(pairs) // 10)]
        out["mutual"] = {"pairs": len(pairs), "mutual_likes": int(mutual.sum()), "mutual_auc": _auc(mutual, m_pred),
                         "top10pct_mutual_share": float(mutual[top].mean()), "mutual_share": float(mutual.mean()),
                         "top10pct_lift": float(mutual[top].mean() / max(mutual.mean(), tfm.EPS))}
    return out


def score(test: list[mp.Triple], pred: np.ndarray, gender: dict[str, str]) -> dict:
    return {**tfm.evaluate(test, pred, gender), "liked": liked_metrics(test, pred)}


HIST_BINS = 20


def plot_data(test: list[mp.Triple], pred: np.ndarray) -> dict:
    """Aggregates for the report's graphs: no ids, and no single rating can be read back."""
    y = np.array([s for _, _, s in test])
    p = np.clip(np.asarray(pred, dtype=float), tfm.EPS, 1 - tfm.EPS)
    by_rater: dict[str, list[int]] = defaultdict(list)
    for i, (a, _, _) in enumerate(test):
        by_rater[a].append(i)
    per_rater = sorted(mp._corr(mp._rank(p[idx]), mp._rank(y[idx]))
                       for idx in map(np.array, by_rater.values()) if len(idx) >= tfm.MIN_RATER)
    return {"calibration_curve": tfm.calibration(y, p, 10)["curve"],
            "predicted_histogram": np.histogram(p, bins=HIST_BINS, range=(0, 1))[0].tolist(),
            "per_rater_spearman": per_rater}


def mean_rmse(train: list[mp.Triple], val: list[mp.Triple]) -> dict[str, float]:
    """RMSE of predicting the mean training rating, on the training and validation ratings."""
    y_train, y_val = np.array([s for *_, s in train]), np.array([s for *_, s in val])
    g = y_train.mean()
    return {"train": float(np.sqrt(((y_train - g) ** 2).mean())), "validation": float(np.sqrt(((y_val - g) ** 2).mean()))}


def drop_slopes(d: dict) -> dict:
    """A constant prediction has no calibration slope: the jitter would make it huge."""
    for key, value in d.items():
        if key in ("calibration_slope", "match_calibration_slope"):
            d[key] = float("nan")
        elif isinstance(value, dict):
            drop_slopes(value)
    return d


# Report


def liked_table(s: dict, models: list[str]) -> str:
    g = lambda m, *path: tfm._get(s, m, SPLIT, "liked", *path)  # noqa: E731
    return tfm.table(
        ["Model", "Liked AUC", f"Precision@{TOP_K} (random)", f"Precision@{TOP_K} lift",
         "Mutual-like AUC", "Top-10% pairs mutual (all)", "Top-10% mutual lift"],
        [[m, tfm.fmt(g(m, "liked_auc")),
          f"{tfm.fmt(g(m, f'precision@{TOP_K}'))} ({tfm.fmt(g(m, f'precision@{TOP_K}_random'))})",
          tfm.fmt(g(m, f"precision@{TOP_K}_lift"), 2), tfm.fmt(g(m, "mutual", "mutual_auc")),
          f"{tfm.fmt(g(m, 'mutual', 'top10pct_mutual_share'))} ({tfm.fmt(g(m, 'mutual', 'mutual_share'))})",
          tfm.fmt(g(m, "mutual", "top10pct_lift"), 2)] for m in models])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(8)

    chosen = json.loads(CHOSEN.read_text())["new_user_tuning"]["chosen"]
    synthetic = tfm.load_profiles()
    splits = json.loads(tfm.SPLITS.read_text())
    ratings = tfm.load_ratings()
    within = lambda split: [r for r in ratings if splits[r[0]] == split and splits[r[1]] == split]  # noqa: E731
    train, val = within("train"), within("validation")
    schools = {p.school for p in synthetic}
    if len(schools) != 1:
        raise SystemExit(f"expected one school in the synthetic data, found {sorted(schools)}")

    real, test, counts = load_truth(next(iter(schools)))
    if {p.user_id for p in real} & {p.user_id for p in synthetic}:
        raise SystemExit("a stand-in id collides with a synthetic user id")
    real_ids = [p.user_id for p in real]
    gender = {p.user_id: p.gender for p in real}
    pairs = [(a, b) for a, b, _ in test]
    print(f"{counts['participants']} participants, {counts['compatible_ratings']} of {counts['ratings']} ratings "
          f"compatible, from {counts['raters']} raters. Training on {len(train)} synthetic ratings, "
          f"stopping on {len(val)}. Chosen: {chosen}")

    g = float(np.mean([s for _, _, s in train]))
    runs, cov, plots = [], {}, []
    y = np.array([s for _, _, s in test])
    for seed in range(args.seeds):
        jitter = np.random.default_rng(seed).uniform(0, 1e-6, len(test))
        out = {"global-mean (random order)": {SPLIT: drop_slopes(score(test, g + jitter, gender))}}
        plot = {"global-mean (random order)": plot_data(test, g + jitter)}
        for label, use_gnn in (("two-tower", False), ("two-tower-gnn", True)):
            start = time.perf_counter()
            cfg = replace(mp.TrainConfig(), seed=seed, **chosen[label])
            scorer = mp.AsymmetricScorer(synthetic, cfg, use_gnn=use_gnn).fit(train, val_ratings=val)
            trained_rows = np.array(sorted({scorer.index[u] for a, b, _ in train for u in (a, b)}))
            pred = predict_new(scorer, featurize_new(scorer, real, trained_rows), real_ids, pairs)
            res = score(test, pred, gender)
            out[label] = {SPLIT: res, "epochs": len(scorer.history), "train_seconds": time.perf_counter() - start}
            plot[label] = {**plot_data(test, pred), "history": scorer.history}
            cov[label] = coverage(scorer.featurizer, real)  # Same for every seed.
            print(f"  [seed {seed}] {label}: {len(scorer.history)} epochs, RMSE {res['overall']['rmse']:.4f}, "
                  f"within-rater Spearman {res['overall']['within']['spearman']:.3f}, "
                  f"liked AUC {res['liked']['liked_auc']:.3f}", flush=True)
        runs.append(out)
        plots.append(plot)

    agg = tfm.mean_sd(runs)
    models = list(runs[0])
    OUT_JSON.write_text(json.dumps({
        "seeds": args.seeds, "ratings_run": tfm.RUN_ID, "sizes": {**counts, "synthetic_train": len(train), "synthetic_validation": len(val)},
        "liked_threshold": LIKED, "config": chosen, "vocabulary_coverage": cov, "aggregate": agg, "per_seed": runs,
        "mean_baseline_rmse": mean_rmse(train, val),
        "observed_histogram": np.histogram(y, bins=HIST_BINS, range=(0, 1))[0].tolist(), "plots_per_seed": plots,
    }, indent=1))

    cov_table = tfm.table(["Field", *cov], [[f, *(f"{cov[m][f]:.0%}" for m in cov)] for f in mp._CATEGORICAL + mp._MULTI])
    md = [
        "## Live study: real participants as new users\n",
        f"{counts['compatible_ratings']} compatible ratings of {counts['ratings']} ({counts['raters']} raters, "
        f"{counts['participants']} participants). Models trained on synthetic ratings only; {args.seeds} seeds, mean ± sd.\n",
        tfm.tables(agg, SPLIT, models),
        f"\n**Likes** (score ≥ {LIKED}, 7 on the 1 to 10 scale):\n", liked_table(agg, models),
        "\n**Share of real profile values the model knows** (school is set to the synthetic value; "
        "unknown values with untrained weights contribute nothing):\n", cov_table,
    ]
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"Wrote {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
