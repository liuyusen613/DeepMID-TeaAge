"""Select an automatic prediction rule on development samples and test it on uploaded CSVs."""

import argparse
import json
from pathlib import Path

import numpy as np

from grouped_tea_age import SEED, cohort, pairs
from run_adjacent_year_tuning import training_views
from run_augmented_grouped import labels, load_training_repeats, unit_peak
from run_augmented_spectral_baseline import differences, fingerprint, model_for
from run_grouped_training_trend import load_holdout, write_rows


YEARS = np.array(["1Y", "3Y", "7Y"])
RULES = {
    "original": (1, 0, 0), "tuned": (0, 1, 0), "spectral_distance": (0, 0, 1),
    "original_distance_15": (.85, 0, .15), "original_distance_30": (.7, 0, .3),
    "tuned_distance_15": (0, .85, .15), "tuned_distance_30": (0, .7, .3),
    "both_models": (.5, .5, 0), "both_distance_30": (.35, .35, .3),
    "both_distance_50": (.25, .25, .5),
}


def rule_scores(original, tuned, distance, weights):
    def rescale(x):
        span = np.ptp(x, axis=1, keepdims=True)
        return (x - x.min(axis=1, keepdims=True)) / np.maximum(span, 1e-12)
    if max(weights) == 1:
        return [original, tuned, distance][int(np.argmax(weights))]
    return sum(w * rescale(x) for w, x in zip(weights, (original, tuned, distance)))


def score_fold(train, test, data):
    grades, years, averages, repeats, reference, query = data
    original, tuned, distance = (np.zeros((len(test), 3)) for _ in range(3))
    for grade in sorted(set(grades[test])):
        library = train[grades[train] == grade]
        idx = np.flatnonzero(grades[test] == grade)
        training = pairs(library, grades)
        variants = training_views(averages, repeats, training)[64]
        lab = labels(years, training)
        a = model_for(.03).fit(np.vstack(variants[:13]), np.tile(lab, 13))
        b = model_for(.1).fit(np.vstack(variants), np.tile(lab, len(variants)))
        left = np.repeat(query[test[idx]], len(library), axis=0)
        right = np.tile(reference[library], (len(idx), 1))
        delta = differences(left, right)
        arrays = (a.predict_proba(delta)[:, 1], b.predict_proba(delta)[:, 1], -np.linalg.norm(left - right, axis=1))
        for target, values in zip((original, tuned, distance), arrays):
            values = values.reshape(len(idx), len(library))
            target[idx] = np.column_stack([values[:, years[library] == age].mean(axis=1) for age in YEARS])
    return original, tuned, distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    ledger, names, signals = cohort()
    grades, _, years, _ = np.array([name.split("_") for name in names]).T
    held, _ = load_holdout(names)
    dev = np.setdiff1d(np.arange(len(names)), held)
    averages = unit_peak(signals)
    repeats = load_training_repeats(ledger, names, dev)
    upload = {r["sample"]: r for r in json.loads(args.features.read_text(encoding="utf-8"))}
    query = np.array([upload[name]["feature"] for name in names])
    data = grades, years, averages, repeats, fingerprint(averages, 64), query
    cells = [dev[(grades[dev] == g) & (years[dev] == y)] for g, y in sorted(set(zip(grades[dev], years[dev])))]
    rng = np.random.default_rng(SEED + 37)
    validation = {name: [] for name in RULES}
    for fold in range(12):
        test = np.sort([rng.choice(cell) for cell in cells])
        train = np.setdiff1d(dev, test)
        scores = score_fold(train, test, data)
        for name, weights in RULES.items():
            calls = YEARS[rule_scores(*scores, weights).argmax(axis=1)]
            errors = np.abs(calls.astype("U1").astype(int) - years[test].astype("U1").astype(int))
            validation[name].extend(errors.tolist())
        print(f"Development {fold+1}/12", flush=True)
    table = [dict(rule=name, correct=errors.count(0), total=len(errors), mean_error=float(np.mean(errors)),
                  gross_errors=sum(error >= 6 for error in errors))
             for name, errors in validation.items()]
    table.sort(key=lambda r: (-r["correct"], r["mean_error"]))
    write_rows(args.out / "development_rules.csv", table)
    selected = table[0]["rule"]
    scores = score_fold(dev, held, data)
    rows = []
    for name in dict.fromkeys(["original", "tuned", "spectral_distance", selected]):
        combined = rule_scores(*scores, RULES[name])
        for number, i in enumerate(held):
            rows.append(dict(rule=name, file=upload[names[i]]["file"], sample=names[i], truth=years[i],
                             predicted=YEARS[combined[number].argmax()]))
    write_rows(args.out / "holdout_predictions.csv", rows)
    summary = [dict(rule=name, correct=sum(r["truth"] == r["predicted"] for r in rows if r["rule"] == name),
                    total=len(held)) for name in dict.fromkeys(r["rule"] for r in rows)]
    write_rows(args.out / "holdout_summary.csv", summary)
    (args.out / "selected_rule.json").write_text(json.dumps({"name": selected, "weights": RULES[selected]}))
    print(table, summary, flush=True)


if __name__ == "__main__":
    main()
