"""Compare regularized spectral-bin models with and without augmented spectra."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from grouped_tea_age import SEED, cohort, pairs
from run_augmented_grouped import WATER, augment, labels, load_training_repeats, summarize, unit_peak
from run_grouped_training_trend import load_holdout, write_rows


def fingerprint(x, bins):
    area = x.reshape(len(x), bins, -1).sum(axis=2)
    return np.sqrt(area / np.maximum(area.sum(axis=1, keepdims=True), 1e-12))


def differences(first, second):
    bands = np.abs(first - second)
    return np.column_stack((bands, bands.sum(axis=1), np.linalg.norm(bands, axis=1)))


def fit_data(averaged, repeats, pair_indices, target, bins, seed, perturb=True, mask=WATER):
    reference = fingerprint(averaged, bins)
    data = differences(reference[pair_indices[:, 0]], reference[pair_indices[:, 1]])
    if repeats is None:
        return data, target
    rng = np.random.default_rng(seed)
    augmented = []
    for _ in range(12):
        views = np.stack([repeats[i][rng.integers(len(repeats[i]))] for i in pair_indices.ravel()])
        if perturb:
            views = augment(views, rng, mask)
        first, second = fingerprint(views, bins).reshape(len(pair_indices), 2, bins).transpose(1, 0, 2)
        augmented.append(differences(first, second))
    return np.vstack([data, *augmented]), np.tile(target, len(augmented) + 1)


def model_for(strength):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=strength, class_weight="balanced", max_iter=1000))


def fixed_ablation(output, averaged, repeats, years, grades, cells, training, held):
    """Compare augmentation components at the development-selected 64-bin setting."""
    bins, strength = 64, .03
    mean_bank = {i: averaged[i:i + 1] for i in training}
    methods = (("mean_only", None, False), ("repeats_only", repeats, False),
               ("perturbed_means", mean_bank, True), ("perturbed_repeats", repeats, True))
    ref = fingerprint(averaged, bins)
    rng = np.random.default_rng(SEED)
    folds = []
    for _ in range(8):
        val = np.sort(np.concatenate([rng.choice(cell, len(cell) // 2, replace=False) for cell in cells]))
        folds.append((pairs(np.setdiff1d(training, val), grades), pairs(val, grades)))
    folds.append((pairs(training, grades), pairs(held, grades)))
    rows = []
    for fold, (train_pairs, test_pairs) in enumerate(folds):
        train_truth, test_truth = labels(years, train_pairs), labels(years, test_pairs)
        evaluation = differences(ref[test_pairs[:, 0]], ref[test_pairs[:, 1]])
        for method, views, perturb in methods:
            data, target = fit_data(averaged, views, train_pairs, train_truth, bins,
                                    SEED if fold == 8 else SEED + fold, perturb)
            scores = model_for(strength).fit(data, target).predict_proba(evaluation)[:, 1]
            rows.append(dict(summarize("holdout" if fold == 8 else "validation", method, 0,
                                       test_truth, scores, .5), fold=fold, training_pair_views=len(target)))
    write_rows(output / "ablation_by_fold.csv", rows)
    summary = []
    for method, _, _ in methods:
        validation = [r["auc"] for r in rows if r["method"] == method and r["stage"] == "validation"]
        held_row = next(r for r in rows if r["method"] == method and r["stage"] == "holdout")
        summary.append(dict(held_row, validation_auc=float(np.mean(validation)),
                            validation_std=float(np.std(validation, ddof=1))))
    write_rows(output / "ablation_summary.csv", summary)
    print(summary, flush=True)

    import matplotlib.pyplot as plt

    pos = np.arange(len(summary))
    plt.figure(figsize=(9, 4.8), layout="constrained")
    for key, label, offset in (("validation_auc", "Mean validation AUC", -.24),
                               ("auc", "Historical holdout AUC", 0),
                               ("balanced", "Historical holdout balanced accuracy", .24)):
        plt.bar(pos + offset, [r[key] for r in summary], width=.22, label=label)
    plt.axhline(.5, color="#777777", linewidth=1, linestyle=":")
    plt.xticks(pos, ["Averaged\nspectra", "Original\nreplicates", "Perturbed\naverages", "Perturbed\nreplicates"])
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Same-grade spectral model with matched hyperparameters")
    plt.legend(loc="lower center", fontsize=9)
    plt.savefig(output / "ablation_accuracy.png", dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixed-ablation", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    ledger, names, means = cohort()
    grades, _, years, _ = np.array([name.split("_") for name in names]).T
    held, _ = load_holdout(names)
    training = np.setdiff1d(np.arange(len(names)), held)
    averaged = unit_peak(means)
    repeats = load_training_repeats(ledger, names, training)
    cells = [training[(grades[training] == g) & (years[training] == y)]
             for g, y in sorted(set(zip(grades[training], years[training])))]
    if args.fixed_ablation:
        fixed_ablation(args.out, averaged, repeats, years, grades, cells, training, held)
        return
    rng = np.random.default_rng(SEED)
    results = []
    for split in range(8):
        val = np.sort(np.concatenate([rng.choice(cell, len(cell) // 2, replace=False) for cell in cells]))
        dev = np.setdiff1d(training, val)
        train_pairs, val_pairs = pairs(dev, grades), pairs(val, grades)
        train_truth, val_truth = labels(years, train_pairs), labels(years, val_pairs)
        for bins in (16, 32, 64):
            reference = fingerprint(averaged, bins)
            evaluation = differences(reference[val_pairs[:, 0]], reference[val_pairs[:, 1]])
            for method, views in (("averaged", None), ("augmented", repeats)):
                data, target = fit_data(averaged, views, train_pairs, train_truth, bins, SEED + split)
                for strength in (.03, .3, 3.):
                    model = model_for(strength).fit(data, target)
                    scores = model.predict_proba(evaluation)[:, 1]
                    results.append(dict(split=split, method=method, bins=bins, strength=strength,
                                        auc=roc_auc_score(val_truth, scores)))
        print(f"Finished development split {split + 1}/8", flush=True)
    write_rows(args.out / "validation_folds.csv", results)
    summary = []
    for method in ("averaged", "augmented"):
        for bins, strength in sorted({(r["bins"], r["strength"]) for r in results}):
            aucs = [r["auc"] for r in results if (r["method"], r["bins"], r["strength"]) == (method, bins, strength)]
            summary.append(dict(method=method, bins=bins, strength=strength,
                                auc_mean=float(np.mean(aucs)), auc_std=float(np.std(aucs, ddof=1))))
    write_rows(args.out / "validation_summary.csv", summary)
    final = []
    train_pairs, test_pairs = pairs(training, grades), pairs(held, grades)
    train_truth, test_truth = labels(years, train_pairs), labels(years, test_pairs)
    for method, views in (("averaged", None), ("augmented", repeats)):
        selected = max((r for r in summary if r["method"] == method), key=lambda r: r["auc_mean"])
        print(selected, flush=True)
        bins = selected["bins"]
        data, target = fit_data(averaged, views, train_pairs, train_truth, bins, SEED)
        reference = fingerprint(averaged, bins)
        evaluation = differences(reference[test_pairs[:, 0]], reference[test_pairs[:, 1]])
        scores = model_for(selected["strength"]).fit(data, target).predict_proba(evaluation)[:, 1]
        final.append(dict(summarize("holdout", method, 0, test_truth, scores, .5),
                          bins=bins, strength=selected["strength"], development_auc=selected["auc_mean"]))
        write_rows(args.out / f"holdout_{method}.csv", [
            dict(left=names[i], right=names[j], same_year=int(label), score=float(score))
            for (i, j), label, score in zip(test_pairs, test_truth, scores)
        ])
    write_rows(args.out / "holdout_metrics.csv", final)
    print(final, flush=True)


if __name__ == "__main__":
    main()
