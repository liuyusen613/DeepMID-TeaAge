"""Train and compare D2O, DMSO and an equal-score fusion on matched tea samples."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

from grouped_tea_age import GRID, ROOT, SEED, cohort, pairs, parameters, spectrum
from run_augmented_grouped import WATER, labels, load_training_repeats, summarize, unit_peak
from run_augmented_spectral_baseline import differences, fingerprint, fit_data, model_for
from run_grouped_training_trend import load_holdout, write_rows

import matplotlib.pyplot as plt


DMSO_RANGES = ((2.35, 2.65), (3.15, 3.55))
DMSO_MASK = np.logical_or.reduce([(GRID[:-1] >= lo) & (GRID[:-1] <= hi) for lo, hi in DMSO_RANGES])
FOLDER = re.compile(r"^(MD|SM|YZ)_(DY|GF|TH)_([137])Y_(FD|FZ)_DMSO_\w+?_rep(\d+)(?:_|$)")
TITLE = re.compile(r"(MD|SM|YZ)(DY|GF|TH)([137])-(FD|FZ)-DMSO(?:-(\d+))?", re.I)
BINS = 64
C = .03


def read_dmso(allowed):
    selected = defaultdict(list)
    digests = {}
    ledger = []
    for directory in sorted((ROOT / "data_processed" / "DMSO_FLAT").iterdir()):
        if not directory.is_dir():
            continue
        match = FOLDER.match(directory.name)
        processed = directory / "pdata/1"
        title_path = processed / "title"
        title = title_path.read_text(encoding="utf-8", errors="replace").strip() if title_path.is_file() else ""
        pulse, medium, sample = "", "", ""
        if match is None:
            status = "unconfirmed_directory"
        else:
            grade, brand, year, site, rep = match.groups()
            sample = f"{grade}_{brand}_{year}Y_{site}"
            named = TITLE.fullmatch(title)
            if not all(path.is_file() for path in (directory / "acqus", processed / "procs", processed / "1r")):
                status = "missing_bruker_data"
            else:
                acq = parameters(directory / "acqus")
                pulse, medium = (acq.get(key, "").strip("<>").upper() for key in ("PULPROG", "SOLVENT"))
                if pulse != "NOESY1D" or medium != "DMSO":
                    status = "other_acquisition"
                elif named is None:
                    status = "unconfirmed_title"
                elif tuple(segment.upper() for segment in named.groups()[:4]) != (grade, brand, year, site):
                    status = "title_conflict"
                elif named[5] is not None and named[5] != rep:
                    status = "replicate_conflict"
                elif sample not in allowed:
                    status = "no_eligible_d2o_match"
                else:
                    digest = hashlib.sha256((processed / "1r").read_bytes()).digest()
                    if digest in digests and digests[digest] != sample:
                        raise ValueError(f"Identical DMSO spectra have conflicting sample IDs: {sample}, {digests[digest]}.")
                    if digest in digests:
                        status = "duplicate"
                    else:
                        selected[sample].append(spectrum(processed, DMSO_RANGES))
                        digests[digest] = sample
                        status = "included"
        ledger.append(dict(directory=directory.name, sample=sample, title=title, pulse=pulse, solvent=medium, status=status))
    return selected, ledger


def same_grade_folds(grades, years, count=8):
    rng = np.random.default_rng(SEED)
    all_samples = np.arange(len(grades))
    cells = [all_samples[(grades == g) & (years == y)] for g, y in sorted(set(zip(grades, years)))]
    if any(len(cell) < 2 for cell in cells):
        raise ValueError("A grade/year cell cannot be represented on both sides of a split.")
    for _ in range(count):
        held = np.sort(np.concatenate([rng.choice(cell, len(cell) // 2, replace=False) for cell in cells]))
        yield np.setdiff1d(all_samples, held), held


def run_split(names, grades, years, views_by_solvent, train, held, fold):
    train_pairs, test_pairs = pairs(train, grades), pairs(held, grades)
    train_truth, test_truth = labels(years, train_pairs), labels(years, test_pairs)
    if len(np.unique(train_truth)) < 2 or len(np.unique(test_truth)) < 2:
        raise ValueError(f"Both classes are required in training and evaluation for fold {fold}.")
    scores, models = {}, {}
    for solvent, (averages, repeats, mask) in views_by_solvent.items():
        data, train_labels = fit_data(averages, repeats, train_pairs, train_truth, BINS, SEED, mask=mask)
        models[solvent] = model_for(C).fit(data, train_labels)
        fingerprinted = fingerprint(averages, BINS)
        features = differences(fingerprinted[test_pairs[:, 0]], fingerprinted[test_pairs[:, 1]])
        scores[solvent] = models[solvent].predict_proba(features)[:, 1]
    scores["fusion"] = (scores["D2O"] + scores["DMSO"]) / 2
    metrics = [summarize(fold, method, 0, test_truth, values, .5) for method, values in scores.items()]
    outputs = [dict(fold=fold, left=names[i], right=names[j], same_year=int(y),
                    **{f"{m}_score": float(values[k]) for m, values in scores.items()})
               for k, ((i, j), y) in enumerate(zip(test_pairs, test_truth))]
    split = [dict(fold=fold, sample=names[i], grade=grades[i], year=years[i], role=role)
             for role, indices in (("train", train), ("test", held)) for i in indices]
    return metrics, outputs, split, models


def plot_metrics(metrics, path):
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for i, (label, values) in enumerate((
        ("ROC AUC", [row["auc"] for row in metrics]),
        ("Same-year recall", [row["same_correct"] / row["same_total"] for row in metrics]),
        ("Cross-year recall", [row["cross_correct"] / row["cross_total"] for row in metrics]),
        ("Balanced accuracy", [row["balanced"] for row in metrics]),
    )):
        ax.bar(x + (i - 1.5) * .19, values, width=.18, label=label)
    ax.set_xticks(x, ["D₂O", "DMSO", "Equal-score fusion"])
    ax.set(ylim=(0, 1.04), ylabel="Score", title="Matched samples on the historical holdout")
    ax.axhline(.5, color="#707070", linestyle=":", linewidth=1)
    ax.legend(loc="upper center", ncols=2, fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=False)
    d2_ledger, d2_names, d2_means = cohort()
    prior_held, _ = load_holdout(d2_names)
    prior_held_names = {d2_names[i] for i in prior_held}
    dmso, dmso_ledger = read_dmso(set(d2_names))
    write_rows(output / "dmso_quality_ledger.csv", dmso_ledger)
    names = sorted(dmso)
    grades, _, years, _ = np.array([name.split("_") for name in names]).T
    held = np.flatnonzero(np.isin(names, list(prior_held_names)))
    train = np.setdiff1d(np.arange(len(names)), held)
    d2_indices = [d2_names.index(name) for name in names]
    d2_by_index = load_training_repeats(d2_ledger, d2_names, d2_indices)
    views = {
        "D2O": (unit_peak(d2_means[d2_indices]),
                {i: d2_by_index[j] for i, j in enumerate(d2_indices)}, WATER),
        "DMSO": (unit_peak(np.array([np.mean(dmso[name], axis=0) for name in names])),
                 {i: list(unit_peak(np.array(dmso[name]))) for i, name in enumerate(names)}, DMSO_MASK),
    }
    settings = dict(seed=SEED, spectral_bins=BINS, logistic_C=C, threshold=.5, masks_ppm={
        "D2O": [[4.5, 5.1]], "DMSO": DMSO_RANGES}, fusion="equal mean of same-year scores",
        matched_samples=len(names), primary_train=len(train), primary_holdout=len(held),
        numbered_splits="Eight repeated grade/year-balanced sample splits; no fitting on evaluation samples in each fold.",
        d2o_spectra=sum(map(len, d2_by_index.values())), dmso_spectra=sum(map(len, dmso.values())))
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(settings, flush=True)
    main, predictions, splits, models = run_split(names, grades, years, views, train, held, "historical")
    write_rows(output / "holdout_metrics.csv", main)
    print(main, flush=True)
    for solvent, model in models.items():
        joblib.dump(model, output / f"{solvent}_spectral_model.joblib")
    sensitivity = []
    for number, (dev, val) in enumerate(same_grade_folds(grades, years), 1):
        metrics, rows, membership, _ = run_split(names, grades, years, views, dev, val, f"group_{number}")
        sensitivity.extend(metrics)
        predictions.extend(rows)
        splits.extend(membership)
    write_rows(output / "repeated_split_metrics.csv", sensitivity)
    averages = []
    for method in ("D2O", "DMSO", "fusion"):
        rows = [row for row in sensitivity if row["method"] == method]
        averages.append(dict(method=method, mean_auc=np.mean([r["auc"] for r in rows]),
                             std_auc=np.std([r["auc"] for r in rows], ddof=1),
                             mean_balanced=np.mean([r["balanced"] for r in rows])))
    write_rows(output / "repeated_split_summary.csv", averages)
    write_rows(output / "predictions.csv", predictions)
    write_rows(output / "sample_splits.csv", splits)
    plot_metrics(main, output / "holdout_accuracy.png")
    print(averages, flush=True)


if __name__ == "__main__":
    main()
