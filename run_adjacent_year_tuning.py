"""Tune reference matching on training samples, then compare on the fixed holdout."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from grouped_tea_age import SEED, cohort, pairs
from run_augmented_grouped import augment, labels, load_training_repeats, unit_peak
from run_augmented_spectral_baseline import differences, fingerprint, model_for
from run_grouped_training_trend import load_holdout, write_rows


YEARS = ("1Y", "3Y", "7Y")
BIN_COUNTS = (32, 64, 128)
VIEW_COUNTS = (0, 12, 36)
STRENGTHS = (.01, .03, .1, .3)
BASELINE = (64, 12, .03)


def training_views(averaged, repeats, training):
    left, right = training.T
    data = {bins: [] for bins in BIN_COUNTS}
    base = np.stack((averaged[left], averaged[right]), axis=1).reshape(-1, averaged.shape[1])
    rng = np.random.default_rng(SEED)
    for view in range(max(VIEW_COUNTS) + 1):
        if view:
            selected = np.stack([repeats[i][rng.integers(len(repeats[i]))] for i in training.ravel()])
            base = augment(selected, rng)
        for bins in BIN_COUNTS:
            features = fingerprint(base, bins)
            data[bins].append(differences(features[::2], features[1::2]))
    return data


def age_scores(model, features, train, query, years):
    links = differences(np.repeat(features[query], len(train), axis=0),
                        np.tile(features[train], (len(query), 1)))
    scores = model.predict_proba(links)[:, 1].reshape(len(query), len(train))
    return np.column_stack([scores[:, years[train] == y].mean(axis=1) for y in YEARS])


def predict(configs, train, test, grades, years, averaged, repeats):
    fp = {b: fingerprint(averaged, b) for b in BIN_COUNTS}
    results = {config: np.zeros((len(test), len(YEARS))) for config in configs}
    for grade in sorted(set(grades[test])):
        library = train[grades[train] == grade]
        positions = np.flatnonzero(grades[test] == grade)
        links = pairs(library, grades)
        target = labels(years, links)
        variants = training_views(averaged, repeats, links)
        for bins, count, strength in configs:
            model = model_for(strength).fit(np.vstack(variants[bins][:count + 1]), np.tile(target, count + 1))
            results[bins, count, strength][positions] = age_scores(model, fp[bins], library, test[positions], years)
    return results


def stats(scores, actual):
    prediction = np.array(YEARS)[scores.argmax(axis=1)]
    adjacent = []
    for first, second in ((0, 1), (1, 2)):
        mask = np.isin(actual, [YEARS[first], YEARS[second]])
        calls = np.where(scores[mask, first] >= scores[mask, second], YEARS[first], YEARS[second])
        adjacent.append(float(np.mean(calls == actual[mask])))
    return dict(correct=int(np.sum(prediction == actual)), total=len(actual),
                accuracy=float(np.mean(prediction == actual)), age_1_vs_3=adjacent[0], age_3_vs_7=adjacent[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=False)
    ledger, names, means = cohort()
    grades, _, years, _ = np.array([name.split("_") for name in names]).T
    holdout, _ = load_holdout(names)
    dev = np.setdiff1d(np.arange(len(names)), holdout)
    repeats = load_training_repeats(ledger, names, dev)
    averages = unit_peak(means)
    cells = [dev[(grades[dev] == g) & (years[dev] == y)] for g, y in sorted(set(zip(grades[dev], years[dev])))]
    configs = list(itertools.product(BIN_COUNTS, VIEW_COUNTS, STRENGTHS))
    rng = np.random.default_rng(SEED + 14)
    metrics = {config: [] for config in configs}
    for fold in range(12):
        validation = np.sort([rng.choice(cell) for cell in cells])
        train = np.setdiff1d(dev, validation)
        scores = predict(configs, train, validation, grades, years, averages, repeats)
        for config, values in scores.items():
            metrics[config].append(stats(values, years[validation]))
        print(f"Validation split {fold + 1}/12", flush=True)
    ranked = []
    for config, entries in metrics.items():
        ranked.append(dict(bins=config[0], augmented_views=config[1], regularization_C=config[2],
                           **{key: float(np.mean([row[key] for row in entries]))
                              for key in ("accuracy", "age_1_vs_3", "age_3_vs_7")}))
    ranked.sort(key=lambda row: (row["accuracy"], min(row["age_1_vs_3"], row["age_3_vs_7"]),
                                 -row["augmented_views"]), reverse=True)
    write_rows(output / "validation_grid.csv", ranked)
    best = ranked[0]
    selected = best["bins"], best["augmented_views"], best["regularization_C"]
    print("Selected on training-side validation:", best, flush=True)
    scores = predict(list(dict.fromkeys([BASELINE, selected])), dev, holdout, grades, years, averages, repeats)
    rows, predictions = [], []
    for method, config in (("baseline", BASELINE), ("selected", selected)):
        values = scores[config]
        row = dict(method=method, bins=config[0], augmented_views=config[1], regularization_C=config[2],
                   **stats(values, years[holdout]))
        rows.append(row)
        print("Historical holdout:", row, flush=True)
        for idx, age_scores_row in zip(holdout, values):
            predictions.append(dict(method=method, sample=names[idx], true_year=years[idx],
                                    prediction=YEARS[age_scores_row.argmax()],
                                    **{f"score_{y}": float(s) for y, s in zip(YEARS, age_scores_row)}))
    write_rows(output / "holdout_metrics.csv", rows)
    write_rows(output / "holdout_predictions.csv", predictions)


if __name__ == "__main__":
    main()
