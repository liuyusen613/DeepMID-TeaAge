"""Evaluate web review flags and two direct same-grade binary age classifiers."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


TASKS = (("YZ", "1Y", "3Y"), ("MD", "3Y", "7Y"))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(samples, strength):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=strength, class_weight="balanced", max_iter=1000))
    return model.fit([row["feature"] for row in samples], [row["year"] for row in samples])


def select_strength(samples, ages):
    cells = [[row for row in samples if row["year"] == year] for year in ages]
    results = []
    for strength in (.01, .03, .1, .3, 1.):
        correct = total = 0
        for test in itertools.product(*cells):
            masked = {row["sample"] for row in test}
            model = fit([row for row in samples if row["sample"] not in masked], strength)
            predictions = model.predict([row["feature"] for row in test])
            correct += sum(estimate == row["year"] for estimate, row in zip(predictions, test))
            total += len(test)
        results.append(dict(strength=strength, correct=correct, total=total, accuracy=correct / total))
    return max(results, key=lambda row: row["accuracy"]), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.features.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    holdout = [row for row in rows if row["group"] == "holdout"]
    review = [dict(sample=r["file"], true_year=r["year"], original=r["review"]["ranked"][0]["year"],
                   tuned=r["review"]["otherYears"][0], distance=r["review"]["distance"][0]["year"],
                   needs_review=r["review"]["needsReview"], candidates="/".join(r["review"]["candidates"]))
              for r in holdout]
    write_rows(args.out / "review_holdout.csv", review)
    accepted = [row for row in review if not row["needs_review"]]
    correct = sum(row["original"] == row["true_year"] for row in accepted)
    write_rows(args.out / "review_summary.csv", [
        dict(total=len(review), accepted=len(accepted), correct=correct,
             wrong=len(accepted) - correct, deferred=len(review) - len(accepted))
    ])
    summary, predictions, validation = [], [], []
    for grade, first, second in TASKS:
        ages = (first, second)
        task = f"{grade}_{first}_{second}"
        training = [r for r in rows if r["group"] == "train" and r["grade"] == grade and r["year"] in ages]
        testing = [r for r in holdout if r["grade"] == grade and r["year"] in ages]
        selected, candidates = select_strength(training, ages)
        validation.extend(dict(task=task, **item) for item in candidates)
        model = fit(training, selected["strength"])
        features = [row["feature"] for row in testing]
        scores = model.predict_proba(features)
        predictions_for_task = []
        for r, score in zip(testing, scores):
            direct = str(model.classes_[np.argmax(score)])
            original = next(item["year"] for item in r["review"]["ranked"] if item["year"] in ages)
            distance = next(item["year"] for item in r["review"]["distance"] if item["year"] in ages)
            result = dict(task=task, sample=r["file"], true_year=r["year"],
                          direct=direct, original_pairwise=original, distance=distance,
                          direct_score_1Y="", direct_score_3Y="", direct_score_7Y="")
            result.update({f"direct_score_{year}": float(value) for year, value in zip(model.classes_, score)})
            predictions_for_task.append(result)
        predictions.extend(predictions_for_task)
        for method in ("direct", "original_pairwise", "distance"):
            summary.append(dict(task=task, method=method,
                                correct=sum(row[method] == row["true_year"] for row in predictions_for_task),
                                holdout=len(testing), training_samples=len(training),
                                validation_accuracy=selected["accuracy"] if method == "direct" else "",
                                strength=selected["strength"] if method == "direct" else ""))
    write_rows(args.out / "binary_validation.csv", validation)
    write_rows(args.out / "binary_predictions.csv", predictions)
    write_rows(args.out / "binary_summary.csv", summary)
    print("Review:", correct, "correct out of", len(accepted), "issued decisions;", len(review) - len(accepted), "deferred")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
