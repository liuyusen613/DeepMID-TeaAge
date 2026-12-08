"""Extend the same-grade experiment on its original, fixed holdout."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from grouped_tea_age import OUT, SEED, cohort, fit_checkpoints, pairs, tf

import matplotlib.pyplot as plt


def load_holdout(names):
    with (OUT / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        original = [
            row for row in csv.DictReader(handle)
            if row["fold"] == "main" and row["method"] == "deepmid_within_grade"
        ]
    held_names = {row[key] for row in original for key in ("left", "right")}
    held = np.array([idx for idx, name in enumerate(names) if name in held_names])
    if len(held) != 18 or len(held_names) != len(held):
        raise ValueError("The original 18 held-out samples did not match the current cohort.")
    return held, original


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_trend(metrics, output):
    steps = [row["steps"] for row in metrics]
    fig, axis = plt.subplots(figsize=(8.6, 4.9), layout="constrained")
    lines = [
        ("same_recall", "Same-year recall", "#BA5733"),
        ("cross_recall", "Cross-year recall", "#32786B"),
        ("balanced_accuracy", "Balanced accuracy", "#204675"),
    ]
    for key, label, color in lines:
        axis.plot(steps, [100 * row[key] for row in metrics], marker="o",
                  linewidth=2, label=label, color=color)
    axis.axhline(50, color="#8D9297", linewidth=1, linestyle="--")
    axis.axhline(100 * (8 / 9 + 10 / 36) / 2, color="#715A93", linewidth=1,
                 linestyle=":", label="Spectral distance balanced accuracy (58.3%)")
    axis.set(xlabel="Training steps", ylabel="Accuracy (%)", ylim=(-3, 103),
             title="Same-grade DeepMID on the fixed holdout")
    axis.set_xticks(steps)
    axis.grid(axis="y", alpha=.22)
    axis.legend(loc="best", fontsize=9)
    axis.text(.01, -.22, "18 held-out samples, 9 same-year pairs, 36 cross-year pairs. Cutoff = 0.5.",
              transform=axis.transAxes, fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", nargs="+", type=int, default=[100, 300, 600, 1000])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = tuple(sorted(set(args.steps)))
    if checkpoints[0] < 1:
        parser.error("Training steps must be positive.")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "metrics.csv").exists():
        parser.error("The output directory already contains metrics. Choose a new directory.")

    _, names, signals = cohort()
    grades, _, years, _ = np.array([name.split("_") for name in names]).T
    held, original = load_holdout(names)
    train = np.setdiff1d(np.arange(len(names)), held)
    train_pairs = pairs(train, grades)
    test_pairs = pairs(held, grades)
    truth = years[test_pairs[:, 0]] == years[test_pairs[:, 1]]
    expected = {(row["left"], row["right"]): row for row in original}
    actual = {(names[i], names[j]): int(label) for (i, j), label in zip(test_pairs, truth)}
    if actual != {pair: int(row["same_year"]) for pair, row in expected.items()}:
        raise ValueError("The new test pairs do not match the original test pairs and labels.")
    x = (signals[:, :-1] / signals.max(axis=1, keepdims=True)).astype("float32")[:, :, None]
    print(f"Python: {sys.executable}; TensorFlow: {tf.__version__}; seed: {SEED}", flush=True)
    print(f"Train samples: {len(train)}; test samples: {len(held)}; test pairs: {len(test_pairs)}", flush=True)

    metrics = []
    for step, scores in fit_checkpoints(x, years, train_pairs, test_pairs, checkpoints):
        called = scores >= .5
        tp = int((called & truth).sum())
        tn = int((~called & ~truth).sum())
        same_total, cross_total = int(truth.sum()), int((~truth).sum())
        same_recall, cross_recall = tp / same_total, tn / cross_total
        auc = roc_auc_score(truth, scores)
        metrics.append(dict(steps=step, same_correct=tp, same_total=same_total, same_recall=same_recall,
                            cross_correct=tn, cross_total=cross_total, cross_recall=cross_recall,
                            accuracy=(tp + tn) / len(truth), balanced_accuracy=(same_recall + cross_recall) / 2,
                            roc_auc=auc, same_score_mean=float(scores[truth].mean()),
                            cross_score_mean=float(scores[~truth].mean())))
        rows = [dict(left=names[i], right=names[j], same_year=int(label), score=float(score),
                     call=int(prediction))
                for (i, j), label, score, prediction in zip(test_pairs, truth, scores, called)]
        if step == 100:
            error = max(abs(row["score"] - float(expected[row["left"], row["right"]]["score"])) for row in rows)
            print(f"100-step maximum score difference vs. original run: {error:.8f}", flush=True)
        write_rows(args.out / f"predictions_{step:04d}.csv", rows)
        write_rows(args.out / "metrics.csv", metrics)
        plot_trend(metrics, args.out / f"accuracy_{step:04d}.png")
        print(f"{step:4d} steps | same {tp}/{same_total} | cross {tn}/{cross_total} "
              f"| balanced {(same_recall + cross_recall) / 2:.2%} | AUC {auc:.4f}", flush=True)
    plot_trend(metrics, args.out / "accuracy_trend.png")


if __name__ == "__main__":
    main()
