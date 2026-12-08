"""Grouped same-grade DeepMID with repeat spectra and on-the-fly perturbations."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

from grouped_tea_age import GRID, ROOT, SEED, build_deepmid, cohort, pairs, spectrum, tf
from run_grouped_training_trend import load_holdout, write_rows

import matplotlib.pyplot as plt


CHECKPOINTS = (100, 300, 600, 1000, 1500)
WATER = (GRID[:-1] >= 4.5) & (GRID[:-1] <= 5.1)


def unit_peak(spectra):
    return (spectra[..., :-1] / spectra.max(axis=-1, keepdims=True)).astype(np.float32)


def load_training_repeats(ledger, names, training):
    repeats = {i: [] for i in training}
    training_ids = {names[i]: i for i in training}
    for row in ledger:
        sample = training_ids.get(row["candidate_group"])
        if sample is not None and row["status"] == "included":
            source = ROOT / "data_processed" / "D2O_FLAT" / row["directory"] / "pdata/1"
            repeats[sample].append(unit_peak(spectrum(source)))
    if any(not views for views in repeats.values()):
        raise ValueError("A training sample has no eligible individual spectrum.")
    return repeats


def labels(years, pair_indices):
    return years[pair_indices[:, 0]] == years[pair_indices[:, 1]]


def partitions(train, grades, years):
    rng = np.random.default_rng(SEED + 1)
    by_cell = {(grade, year): train[(grades[train] == grade) & (years[train] == year)]
               for grade, year in sorted(set(zip(grades[train], years[train])))}
    validation = np.sort(np.concatenate([rng.choice(group, len(group) // 2, replace=False)
                                         for group in by_cell.values()]))
    return np.setdiff1d(train, validation), validation


def augment(x, rng, mask=WATER):
    """Shift at most 0.0088 ppm, add mild noise, and preserve the solvent mask."""
    shifts = rng.integers(-8, 9, size=len(x))
    points = np.arange(x.shape[1])[None, :] - shifts[:, None]
    moved = np.take_along_axis(x, np.clip(points, 0, x.shape[1] - 1), axis=1)
    moved[(points < 0) | (points >= x.shape[1])] = 0
    noise = rng.normal(0, rng.uniform(.0003, .0012, (len(x), 1)), moved.shape).astype(np.float32)
    moved += noise
    np.maximum(moved, 0, out=moved)
    moved[:, mask] = 0
    return moved


def predict(model, averaged, evaluation):
    scores = []
    for batch in np.array_split(evaluation, max(1, int(np.ceil(len(evaluation) / 16)))):
        left, right = averaged[batch[:, 0], :, None], averaged[batch[:, 1], :, None]
        score = (model([left, right], training=False) + model([right, left], training=False)) / 2
        scores.extend(score.numpy().ravel())
    return np.array(scores)


def train_checkpoints(averaged, repeats, training, evaluation, years, steps):
    tf.keras.utils.set_random_seed(SEED)
    pair_rng = np.random.default_rng(SEED)
    aug_rng = np.random.default_rng(SEED + 2)
    model = build_deepmid(averaged.shape[1])
    same = labels(years, training)
    pools = (training[~same], training[same])
    if min(map(len, pools)) == 0:
        raise ValueError("Training requires both same-year and cross-year pairs.")
    targets = np.repeat([0., 1.], 4)
    for step in range(1, max(steps) + 1):
        batch = np.vstack([pool[pair_rng.integers(len(pool), size=4)] for pool in pools])
        reverse = pair_rng.random(8) < .5
        batch[reverse] = batch[reverse, ::-1]
        if repeats is None:
            first, second = averaged[batch[:, 0]], averaged[batch[:, 1]]
        else:
            views = np.stack([repeats[i][aug_rng.integers(len(repeats[i]))] for i in batch.ravel()])
            first, second = augment(views, aug_rng).reshape(8, 2, -1).transpose(1, 0, 2)
        model.train_on_batch([first[..., None], second[..., None]], targets)
        if step in steps:
            yield step, predict(model, averaged, evaluation)


def summarize(stage, method, step, truth, scores, cutoff):
    call = scores >= cutoff
    return dict(
        stage=stage, method=method, step=step, cutoff=float(cutoff), auc=roc_auc_score(truth, scores),
        balanced=balanced_accuracy_score(truth, call), same_correct=int((call & truth).sum()),
        same_total=int(truth.sum()), cross_correct=int((~call & ~truth).sum()),
        cross_total=int((~truth).sum()),
    )


def report_validation(rows, output):
    for method in ("averaged", "augmented"):
        values = [r for r in rows if r["method"] == method]
        if not values:
            continue
        plt.plot([r["step"] for r in values], [r["auc"] for r in values], marker="o", label=f"{method} AUC")
        plt.plot([r["step"] for r in values], [r["balanced"] for r in values], marker="s",
                 linestyle="--", label=f"{method} balanced accuracy")
    plt.axhline(.5, color="#777777", linewidth=1, linestyle=":")
    plt.ylim(0, 1)
    plt.xlabel("Training steps")
    plt.ylabel("Score")
    plt.title("Sample-grouped development validation, threshold 0.5")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out
    output.mkdir(parents=True, exist_ok=False)
    ledger, names, means = cohort()
    grades, _, years, _ = np.array([name.split("_") for name in names]).T
    held, original = load_holdout(names)
    training = np.setdiff1d(np.arange(len(names)), held)
    development, validation = partitions(training, grades, years)
    averaged = unit_peak(means)
    repeats = load_training_repeats(ledger, names, training)
    settings = dict(
        historical_train_samples=len(training), eligible_train_spectra=sum(map(len, repeats.values())),
        development_samples=len(development), development_spectra=sum(len(repeats[i]) for i in development),
        validation_samples=len(validation), holdout_samples=len(held), checkpoints=CHECKPOINTS, seed=SEED,
        max_shift_ppm=float(8 * (GRID[1] - GRID[0])), noise_sd=[.0003, .0012],
        selection="Highest internal validation ROC AUC; earliest step breaks ties.",
    )
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(settings, flush=True)
    dev_pairs = pairs(development, grades)
    val_pairs = pairs(validation, grades)
    val_truth = labels(years, val_pairs)
    val_rows, selection = [], {}
    for method, views in (("averaged", None), ("augmented", repeats)):
        best_auc = -1
        for step, scores in train_checkpoints(averaged, views, dev_pairs, val_pairs, years, CHECKPOINTS):
            row = summarize("validation", method, step, val_truth, scores, .5)
            val_rows.append(row)
            write_rows(output / "validation.csv", val_rows)
            report_validation(val_rows, output / f"validation_{method}_{step:04d}.png")
            print(row, flush=True)
            if row["auc"] > best_auc:
                best_auc = row["auc"]
                fpr, tpr, thresholds = roc_curve(val_truth, scores)
                index = np.argmax((tpr - fpr)[1:]) + 1
                selection[method] = (step, thresholds[index])
    report_validation(val_rows, output / "validation_trend.png")

    # The historical holdout is used once per selected model, after validation-based selection.
    test_pairs = pairs(held, grades)
    truth = labels(years, test_pairs)
    original_labels = {(row["left"], row["right"]): int(row["same_year"]) for row in original}
    if original_labels != {(names[i], names[j]): int(label) for (i, j), label in zip(test_pairs, truth)}:
        raise ValueError("Holdout pair labels differ from the prior experiment.")
    final_rows = []
    for method, views in (("averaged", None), ("augmented", repeats)):
        step, cutoff = selection[method]
        _, scores = next(train_checkpoints(averaged, views, pairs(training, grades), test_pairs, years, (step,)))
        final_rows.append(summarize("holdout_at_0.5", method, step, truth, scores, .5))
        final_rows.append(summarize("holdout_at_validation_cutoff", method, step, truth, scores, cutoff))
        write_rows(output / f"holdout_{method}.csv", [
            dict(left=names[i], right=names[j], same_year=int(label), score=float(score))
            for (i, j), label, score in zip(test_pairs, truth, scores)
        ])
        write_rows(output / "holdout_metrics.csv", final_rows)
        print(final_rows[-2:], flush=True)

    at_default = [row for row in final_rows if row["stage"] == "holdout_at_0.5"]
    ticks = np.arange(len(at_default))
    for offset, (label, column) in zip((-0.22, 0, 0.22), (
        ("Same-year recall", "same"), ("Cross-year recall", "cross"), ("Balanced accuracy", "balanced"),
    )):
        values = [row["balanced"] if column == "balanced" else row[f"{column}_correct"] / row[f"{column}_total"]
                  for row in at_default]
        plt.bar(ticks + offset, values, width=.20, label=label)
    plt.xticks(ticks, [row["method"] for row in at_default])
    plt.ylim(0, 1.05)
    plt.legend()
    plt.ylabel("Accuracy")
    plt.title("Historical holdout, threshold 0.5")
    plt.tight_layout()
    plt.savefig(output / "holdout_accuracy.png", dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
