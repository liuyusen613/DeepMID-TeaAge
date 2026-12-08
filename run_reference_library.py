"""Predict one held-out tea's age against training references of the same grade."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from grouped_tea_age import SEED, cohort, pairs
from run_augmented_grouped import labels, load_training_repeats, unit_peak
from run_augmented_spectral_baseline import differences, fingerprint, fit_data, model_for
from run_grouped_training_trend import load_holdout, write_rows

import matplotlib.pyplot as plt


AGES = ("1Y", "3Y", "7Y")
BINS = 64
C = .03
METHODS = {
    "grade_distance": "Spectral distance",
    "grade_model": "Separate grade models",
    "shared_model": "Shared model",
}


def fit_matcher(averages, repeats, grades, years, indices):
    training = pairs(indices, grades)
    x, y = fit_data(averages, repeats, training, labels(years, training), BINS, SEED)
    return model_for(C).fit(x, y)


def evaluate_split(fold, names, grades, years, averages, repeats, fp, train, test):
    if set(train) & set(test):
        raise ValueError("One or more tea samples occur on both sides of the split.")
    shared = fit_matcher(averages, repeats, grades, years, train)
    by_grade = {g: train[grades[train] == g] for g in sorted(set(grades))}
    matchers = {g: fit_matcher(averages, repeats, grades, years, references)
                for g, references in by_grade.items()}
    results, matches = [], []
    for sample in test:
        grade = grades[sample]
        references = by_grade[grade]
        vectors = differences(np.repeat(fp[sample:sample + 1], len(references), axis=0), fp[references])
        scored = {
            "grade_distance": -np.linalg.norm(fp[references] - fp[sample], axis=1),
            "grade_model": matchers[grade].predict_proba(vectors)[:, 1],
            "shared_model": shared.predict_proba(vectors)[:, 1],
        }
        groups = {age: years[references] == age for age in AGES}
        if any(not group.any() for group in groups.values()):
            raise ValueError(f"Missing reference year for {grade} in {fold}.")
        for method, values in scored.items():
            score_by_age = {age: float(values[group].mean()) for age, group in groups.items()}
            winner, runner_up, _ = sorted(AGES, key=score_by_age.get, reverse=True)
            results.append(dict(
                fold=fold, method=method, sample=names[sample], grade=grade,
                true_year=years[sample], predicted_year=winner, correct=int(winner == years[sample]),
                margin=score_by_age[winner] - score_by_age[runner_up],
                **{f"score_{age}": score_by_age[age] for age in AGES},
                **{f"references_{age}": int(groups[age].sum()) for age in AGES},
            ))
            if fold == "historical":
                matches.extend(dict(method=method, sample=names[sample], reference=names[ref],
                                    reference_year=years[ref], score=float(value))
                               for ref, value in zip(references, values))
    return results, matches


def accuracy_rows(results):
    summaries = []
    for fold in dict.fromkeys(row["fold"] for row in results):
        for method in METHODS:
            chosen = [r for r in results if r["fold"] == fold and r["method"] == method]
            for grade in ("ALL", *sorted({r["grade"] for r in chosen})):
                group = chosen if grade == "ALL" else [r for r in chosen if r["grade"] == grade]
                correct = sum(r["correct"] for r in group)
                summaries.append(dict(fold=fold, method=method, grade=grade, correct=correct,
                                      samples=len(group), accuracy=correct / len(group)))
    return summaries


def plot_holdout(results, output):
    fig, axes = plt.subplots(1, len(METHODS), figsize=(10.8, 3.8), layout="constrained")
    for ax, (method, title) in zip(axes, METHODS.items()):
        selected = [r for r in results if r["fold"] == "historical" and r["method"] == method]
        cm = confusion_matrix([r["true_year"] for r in selected], [r["predicted_year"] for r in selected],
                              labels=AGES)
        ax.imshow(cm, vmin=0, vmax=6, cmap="Blues")
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] >= 4 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=AGES, yticklabels=AGES,
               xlabel="Predicted age", ylabel="Recorded age", title=f"{title}\n{int(cm.trace())}/{len(selected)} correct")
    fig.suptitle("Age prediction for individual held-out tea samples")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=False)
    ledger, names, means = cohort()
    grades, _, years, _ = np.array([name.split("_") for name in names]).T
    all_ids = np.arange(len(names))
    repeats = load_training_repeats(ledger, names, all_ids)
    averages = unit_peak(means)
    fp = fingerprint(averages, BINS)
    historical, _ = load_holdout(names)
    by_cell = [all_ids[(grades == g) & (years == y)]
               for g, y in sorted(set(zip(grades, years)))]
    rng = np.random.default_rng(SEED)
    held_sets = {"historical": historical}
    for number in range(1, 13):
        held_sets[f"group_{number:02d}"] = np.sort(np.concatenate([
            rng.choice(cell, 2, replace=False) for cell in by_cell
        ]))
    results, matches, membership = [], [], []
    for fold, test in held_sets.items():
        train = np.setdiff1d(all_ids, test)
        rows, references = evaluate_split(fold, names, grades, years, averages, repeats, fp, train, test)
        results.extend(rows)
        matches.extend(references)
        membership.extend(dict(fold=fold, sample=names[i], grade=grades[i], year=years[i], role=role)
                          for role, indices in (("reference", train), ("unknown", test)) for i in indices)
        print(f"Finished {fold}: {len(train)} references, {len(test)} unknown samples", flush=True)
    metrics = accuracy_rows(results)
    write_rows(output / "predictions.csv", results)
    write_rows(output / "historical_reference_scores.csv", matches)
    write_rows(output / "sample_splits.csv", membership)
    write_rows(output / "sample_accuracy.csv", metrics)
    summary = []
    for method in METHODS:
        seen = [r for r in metrics if r["method"] == method and r["grade"] == "ALL"]
        historical = next(r for r in seen if r["fold"] == "historical")
        repeated = [r["accuracy"] for r in seen if r["fold"] != "historical"]
        summary.append(dict(method=method, historical_correct=historical["correct"],
                            historical_total=historical["samples"], repeated_mean_accuracy=float(np.mean(repeated)),
                            repeated_sd_accuracy=float(np.std(repeated, ddof=1))))
    write_rows(output / "summary.csv", summary)
    (output / "settings.json").write_text(json.dumps(dict(
        solvent="D2O", seed=SEED, spectral_bins=BINS, logistic_C=C,
        score="Mean pair similarity within each reference year, restricted to the known grade",
        historical_holdout="Same 18 sample IDs as previously used",
        repeats="Twelve seeded sample-level splits with 2 held out per grade/year cell",
    ), indent=2), encoding="utf-8")
    plot_holdout(results, output / "holdout_confusion.png")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
