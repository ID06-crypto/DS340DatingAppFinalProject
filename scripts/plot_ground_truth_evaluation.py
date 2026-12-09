"""Graphs for evaluation_results.md, from exports/ground_truth_evaluation.json.

    python scripts/evaluate_ground_truth.py          # writes the json this reads
    python scripts/plot_ground_truth_evaluation.py   # writes exports/figures/ground_truth/*.png

Reads only aggregate results (no participant ids) and the synthetic cold-start results in
exports/results_first_training.json, for comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "exports" / "ground_truth_evaluation.json"
SYNTHETIC = ROOT / "exports" / "results_first_training.json"
OUT = ROOT / "exports" / "figures" / "ground_truth"

BASELINE, TT, GNN = "global-mean (random order)", "two-tower", "two-tower-gnn"
NAMES = {BASELINE: "Baseline (random order)", TT: "Two-tower", GNN: "Two-tower + GNN"}
COLOR = {BASELINE: "#8c8c8c", TT: "#257de0", GNN: "#f47230"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6,
})


def get(d, *path):
    for p in path:
        d = d[p]
    return d


def bootstrap_ci(values: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean, resampling raters."""
    v = np.array([x for x in values if not np.isnan(x)])
    means = np.random.default_rng(seed).choice(v, (n, len(v))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def loss_curves(plots: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, model in zip(axes, (TT, GNN)):
        c = COLOR[model]
        for seed, run in enumerate(plots):
            h = run[model]["history"]
            ep = [r["epoch"] for r in h]
            ax.plot(ep, [r["train_bce"] for r in h], color=c, alpha=0.45, ls="--", lw=1.2,
                    label="Training ratings" if seed == 0 else None)
            ax.plot(ep, [r["val_bce"] for r in h], color=c, lw=1.6,
                    label="Validation users (early stopping)" if seed == 0 else None)
            best = min(h, key=lambda r: r["val_bce"])
            ax.plot(best["epoch"], best["val_bce"], "o", ms=6, color=c, mec="white", mew=1.5,
                    label="Kept epoch (lowest validation loss)" if seed == 0 else None)
        ax.set_title(NAMES[model])
        ax.set_xlabel("Epoch")
        ax.legend(loc="upper right", fontsize=8.5)
    axes[0].set_ylabel("Binary cross-entropy (soft labels)")
    fig.suptitle("Training loss by epoch: 5 seeds, synthetic data only", x=0.01, ha="left", fontweight="bold", y=1.03)
    save(fig, "1_loss_by_epoch.png")


def synthetic_vs_real(agg: dict, synth: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    rows = [TT, GNN]
    for y, model in enumerate(rows):
        s = get(synth, model, "test", "overall", "within", "spearman")
        r = get(agg, model, "ground_truth", "overall", "within", "spearman")
        c = COLOR[model]
        ax.plot([s["mean"], r["mean"]], [y, y], color=c, lw=2, alpha=0.5)
        ax.errorbar(s["mean"], y, xerr=s["sd"], fmt="o", ms=9, mfc="white", mec=c, mew=2, ecolor=c)
        ax.errorbar(r["mean"], y, xerr=r["sd"], fmt="o", ms=9, color=c, mec="white", mew=1.5, ecolor=c)
        ax.annotate(f"{s['mean']:.2f}", (s["mean"], y), xytext=(0, 9), textcoords="offset points", ha="center", color=INK, fontsize=9)
        ax.annotate(f"{r['mean']:.2f}", (r["mean"], y), xytext=(0, 9), textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(range(len(rows)), [NAMES[m] for m in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.1, 0.7)
    ax.set_xlabel("Within-rater Spearman (0 = random order, 1 = perfect)")
    ax.plot([], [], "o", mfc="white", mec=INK_2, mew=2, label="Synthetic test users (new to the model)")
    ax.plot([], [], "o", color=INK_2, label="Real participants (new to the model)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("Ranking each person's candidates: synthetic vs real users")
    save(fig, "2_synthetic_vs_real.png")


def chance_panels(agg: dict) -> None:
    panels = [
        ("Within-rater Spearman,\nmen rating women", ("by_direction", "man->woman", "within", "spearman"), 0.0),
        ("Within-rater Spearman,\nwomen rating men", ("by_direction", "woman->man", "within", "spearman"), 0.0),
        ("Liked vs not liked\n(AUC)", ("liked", "liked_auc"), 0.5),
        ("Precision@3,\nlift over random", ("liked", "precision@3_lift"), 1.0),
    ]
    models = [BASELINE, TT, GNN]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    for ax, (title, path, chance) in zip(axes, panels):
        for y, m in enumerate(models):
            path_full = ("ground_truth", *path) if path[0] == "liked" else ("ground_truth", *path)
            cell = get(agg, m, *path_full)
            ax.errorbar(cell["mean"], y, xerr=cell["sd"], fmt="o", ms=8, color=COLOR[m], ecolor=COLOR[m],
                        mec="white", mew=1.5, capsize=0)
            ax.annotate(f"{cell['mean']:.2f}", (cell["mean"], y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK)
        ax.axvline(chance, color=INK_2, lw=1, ls=":")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-0.6, len(models) - 0.3)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim()
        pad = max(abs(lo - chance), abs(hi - chance)) * 1.15
        ax.set_xlim(chance - pad, chance + pad)
        ax.set_yticks(range(len(models)), [NAMES[m] for m in models] if ax is axes[0] else [])
    fig.suptitle("Real participants vs chance (dotted line). Mean ± sd over 5 seeds",
                 x=0.01, ha="left", fontweight="bold", y=1.12)
    save(fig, "3_metrics_vs_chance.png")


def per_rater(plots: list[dict]) -> dict:
    models = [BASELINE, TT, GNN]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    rng = np.random.default_rng(0)
    cis = {}
    for y, m in enumerate(models):
        v = np.array(plots[0][m]["per_rater_spearman"])
        ax.scatter(v, y + rng.uniform(-0.15, 0.15, len(v)), s=22, color=COLOR[m], alpha=0.7, edgecolor="white", linewidth=0.6)
        lo, hi = bootstrap_ci(list(v))
        cis[m] = (float(np.nanmean(v)), lo, hi)
        ax.plot([lo, hi], [y - 0.3, y - 0.3], color=INK, lw=2)
        ax.plot(np.nanmean(v), y - 0.3, "|", color=INK, ms=10, mew=2)
        ax.annotate(f"mean {np.nanmean(v):.2f}  (95% CI {lo:.2f} to {hi:.2f})", (hi, y - 0.3),
                    xytext=(6, -3), textcoords="offset points", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK_2, lw=1, ls=":")
    ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 1.05)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Spearman between predicted and real scores, for one rater (dot = one rater, seed 0)")
    ax.set_title(f"Ranking quality per rater ({len(plots[0][TT]['per_rater_spearman'])} raters)")
    save(fig, "4_per_rater_spearman.png")
    return cis


def calibration(plots: list[dict], mean_obs: float) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls=":")
    ax.annotate("perfect calibration", (0.78, 0.8), rotation=42, fontsize=8.5, color=INK_2, ha="center")
    ax.axhline(mean_obs, color=INK_2, lw=1, ls="--")
    ax.annotate(f"average real score {mean_obs:.2f}", (0.98, mean_obs - 0.04), fontsize=8.5, color=INK_2, ha="right")
    for m in (TT, GNN):
        curves = np.array([run[m]["calibration_curve"] for run in plots])  # seeds x bins x (pred, obs, n)
        x, y = curves[:, :, 0].mean(axis=0), curves[:, :, 1].mean(axis=0)
        ax.plot(x, y, "-o", color=COLOR[m], ms=5, mec="white", mew=1, label=NAMES[m])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted score (10 equal-size bins)")
    ax.set_ylabel("Average real score in the bin")
    ax.set_title("Calibration on real participants")
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "5_calibration.png")


def distributions(data: dict) -> None:
    edges = np.linspace(0, 1, len(data["observed_histogram"]) + 1)
    width = edges[1] - edges[0]
    rows = [("Real scores", np.array(data["observed_histogram"], float), COLOR[BASELINE])]
    for m in (TT, GNN):
        h = np.mean([run[m]["predicted_histogram"] for run in data["plots_per_seed"]], axis=0)
        rows.append((f"{NAMES[m]} predictions", h, COLOR[m]))
    fig, axes = plt.subplots(3, 1, figsize=(7, 5.2), sharex=True, sharey=True)
    for ax, (label, h, c) in zip(axes, rows):
        share = h / h.sum()
        ax.bar(edges[:-1], share, width=width * 0.92, align="edge", color=c)
        ax.set_title(label, fontsize=10)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.grid(axis="x", visible=False)
    axes[-1].set_xlabel("Score (0 to 1; 7 out of 10 is 0.67)")
    axes[1].set_ylabel("Share of ratings")
    fig.suptitle(f"What real people gave vs what the models predicted ({int(rows[0][1].sum())} compatible ratings)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "6_score_distribution.png")


def coverage(cov: dict) -> None:
    fields = ["gender", "looking_for", "school", "interested_in", "religion", "major", "interests", "job", "clubs"]
    v = [cov[TT][f] for f in fields]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(range(len(fields)), v, color=COLOR[TT], height=0.7)
    for i, x in enumerate(v):
        ax.annotate(f"{x:.0%}", (x, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(fields)), [f + " (set)" if f == "school" else f for f in fields])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of real participants' values the model learned from synthetic profiles")
    ax.set_title("How much of a real profile the model can read")
    ax.annotate("school is set to the single synthetic value; blank religions aren't counted",
                (0, -0.3), xycoords="axes fraction", fontsize=8, color=INK_2)
    save(fig, "7_vocabulary_coverage.png")


def rmse_by_epoch(plots, baseline, key, where, name):
    """RMSE at each epoch for both models (one line per seed), with the mean-prediction RMSE."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for model in (TT, GNN):
        c = COLOR[model]
        for seed, run in enumerate(plots):
            history = run[model]["history"]
            ax.plot([r["epoch"] for r in history], [r[key] for r in history], color=c, alpha=0.8, lw=1.3,
                    label=NAMES[model] if seed == 0 else None)
            best = min(history, key=lambda r: r["val_bce"])  # The epoch early stopping keeps.
            ax.plot(best["epoch"], best[key], "o", ms=6, color=c, mec="white", mew=1.5,
                    label="Kept epoch" if seed == 0 and model == GNN else None)
    ax.axhline(baseline, color=COLOR[BASELINE], lw=1.6, ls="--", label=f"Predicting the mean ({baseline:.3f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (score from 0 to 1)")
    ax.set_title(f"RMSE by epoch on {where}: 5 seeds per model")
    ax.set_ylim(top=baseline + 0.012)  # Room above the mean line.
    ax.legend(loc="center right", fontsize=8.5)
    save(fig, name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS.read_text())
    agg, plots = data["aggregate"], data["plots_per_seed"]
    synth = json.loads(SYNTHETIC.read_text())["aggregate"]["cold_start"]
    loss_curves(plots)
    synthetic_vs_real(agg, synth)
    chance_panels(agg)
    cis = per_rater(plots)
    calibration(plots, get(agg, TT, "ground_truth", "overall", "mean_obs", "mean"))
    distributions(data)
    coverage(data["vocabulary_coverage"])
    rmse_by_epoch(plots, data["mean_baseline_rmse"]["train"], "train_rmse", "synthetic training ratings", "8_rmse_by_epoch_training.png")
    rmse_by_epoch(plots, data["mean_baseline_rmse"]["validation"], "val_rmse", "synthetic validation users", "9_rmse_by_epoch_validation.png")
    print("per-rater Spearman, mean and 95% CI over raters:", {k: tuple(round(x, 3) for x in v) for k, v in cis.items()})


if __name__ == "__main__":
    main()
