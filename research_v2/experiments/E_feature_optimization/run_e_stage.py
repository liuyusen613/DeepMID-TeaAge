"""Execute E1, E2 and E3 in order, then score one frozen validation batch."""

from collections import Counter
from pathlib import Path
import subprocess

import joblib
import numpy as np

from e_pipeline import (HERE, ROOT, SEED, RUNS, GRADES, YEARS, features, fit_training, hash_file,
                        leave_one_out, preflight, read_csv, require, scoring_without_labels, summarize)
from e_stability import review_windows
from prepare_dataset import write_csv, write_json
from run_baseline import now

CANDIDATES = ("E1", "E2", "E3")
OUT = HERE / "results"


def records_by_grade(rows, grade):
    return [row for row in rows if grade == "ALL" or row["grade"] == grade]


def directional_errors(rows, grade, first, second):
    return sum(r["grade"] == grade and r["true_year"] == first and r["predicted_year"] == second for r in rows)


def target_errors(rows):
    return (directional_errors(rows, "YZ", "1Y", "3Y") + directional_errors(rows, "YZ", "3Y", "1Y"),
            directional_errors(rows, "SM", "3Y", "7Y") + directional_errors(rows, "SM", "7Y", "3Y"))


def metrics(arms, split):
    rows, matrix = [], []
    for arm, predictions in arms.items():
        for grade in ("ALL", *GRADES):
            subset = records_by_grade(predictions, grade)
            current = summarize(subset)
            control = summarize(records_by_grade(arms["B1"], grade))
            counts = Counter((r["true_year"], r["predicted_year"]) for r in subset)
            actual = Counter(r["true_year"] for r in subset)
            rows.append(dict(split=split, arm=arm, experiment_id=RUNS[arm][0], grade=grade, **current,
                             macro_f1_delta_vs_b1=current["macro_f1"] - control["macro_f1"],
                             accuracy_delta_vs_b1=current["accuracy"] - control["accuracy"],
                             balanced_accuracy_delta_vs_b1=current["balanced_accuracy"] - control["balanced_accuracy"],
                             **{f"{year}_recall_correct": counts[year, year] for year in YEARS},
                             **{f"{year}_recall_support": actual[year] for year in YEARS}))
            matrix.extend(dict(split=split, arm=arm, grade=grade, true_year=a, predicted_year=b, count=counts[a, b])
                          for a in YEARS for b in YEARS)
    return rows, matrix


def evaluate_gate(arm, validation, loo, paired):
    b1_f1, current_f1 = (summarize(validation[key])["macro_f1"] for key in ("B1", arm))
    base_loo, arm_loo = (summarize(loo[key])["macro_f1"] for key in ("B1", arm))
    base_yz, base_sm = target_errors(loo["B1"])
    arm_yz, arm_sm = target_errors(loo[arm])
    fixed = [r["sample_id"] for r in paired if r["outcome_vs_b1"] == "corrected" and r["grade"] in ("YZ", "SM")]
    lost = [r["sample_id"] for r in paired if r["outcome_vs_b1"] == "regressed"]
    criteria = dict(validation_macro_f1_above_b1=current_f1 > b1_f1, corrected_yz_or_sm=bool(fixed),
                    preserved_all_b1_correct=not lost, loo_macro_f1_at_least_b1=arm_loo >= base_loo,
                    loo_yz_1_3_errors_not_higher=arm_yz <= base_yz, loo_sm_3_7_errors_not_higher=arm_sm <= base_sm)
    return dict(criteria=criteria, passes=all(criteria.values()), corrected_yz_or_sm_ids=fixed,
                regressed_ids=lost, validation_macro_f1=current_f1, b1_validation_macro_f1=b1_f1,
                loo_macro_f1=arm_loo, b1_loo_macro_f1=base_loo, loo_yz_1_3_errors=arm_yz,
                b1_loo_yz_1_3_errors=base_yz, loo_sm_3_7_errors=arm_sm, b1_loo_sm_3_7_errors=base_sm)


def fit_and_freeze_queries(arm, directory, cohorts, arrays, subjects):
    raw, parameters, fit_log = [], [], {}
    for grade in GRADES:
        train = cohorts[grade]
        train_x, valid_x = arrays[arm][grade]
        labels = [s.year for s in train]
        fitted = fit_training(arm, train_x, labels)
        selector = fitted.named_steps["variance"]
        scaler = fitted.named_steps["scale"]
        svc = fitted.named_steps["svc"]
        retained = dict(zip(np.flatnonzero(selector.get_support()), range(len(scaler.mean_)), strict=True))
        for segment in range(64):
            idx = retained.get(segment)
            parameters.append(dict(grade=grade, segment=segment + 1, kept=idx is not None,
                                   fit_n=len(labels), train_mean=float(scaler.mean_[idx]) if idx is not None else None,
                                   train_std_ddof0=float(np.sqrt(scaler.var_[idx])) if idx is not None else None,
                                   scaling_divisor=float(scaler.scale_[idx]) if idx is not None else None))
        path = directory / f"{grade}.joblib"
        joblib.dump(fitted, path)
        saved = joblib.load(path)
        require(np.array_equal(saved.named_steps["scale"].scale_, scaler.scale_) and
                np.array_equal(saved.named_steps["svc"].dual_coef_, svc.dual_coef_), f"Saved model changed for {arm}/{grade}")
        raw.extend(scoring_without_labels(saved, valid_x, subjects[grade]))
        order = np.argsort(scaler.var_, kind="stable")[:5]
        fit_log[grade] = dict(train_ids=[s.sample_id for s in train], train_year_counts=dict(Counter(labels)),
                              fit_n=int(scaler.n_samples_seen_), retained_features=len(retained),
                              scaling_divisor_min=float(scaler.scale_.min()), scaling_divisor_max=float(scaler.scale_.max()),
                              smallest_std_nonconstant_segments=[int(np.flatnonzero(selector.get_support())[i] + 1) for i in order],
                              svc_fit_status=int(svc.fit_status_), svc_iterations=svc.n_iter_.tolist(),
                              model_sha256=hash_file(path))
    require(len(raw) == len({r["sample_id"] for r in raw}) == 9 and all("true_year" not in row for row in raw),
            "Invalid label-free validation predictions")
    write_csv(directory, "validation_predictions_before_scoring.csv", raw)
    write_csv(directory, "scaling_parameters.csv", parameters)
    return fit_log


def score_frozen(directory, sha, truth, origin):
    file = directory / "validation_predictions_before_scoring.csv"
    require(hash_file(file) == sha, f"Predictions changed after freezing: {directory.name}")
    predicted = read_csv(file)
    require(len(predicted) == len(truth) == 9 and {r["sample_id"] for r in predicted} == set(truth),
            "Missing fixed validation identity")
    rows = []
    for r in predicted:
        sample = truth[r["sample_id"]]
        require(r["grade"] == sample.grade and int(r["views"]) == len(sample.scans), "Validation metadata mismatch")
        rows.append(dict(sample_id=sample.sample_id, grade=sample.grade, true_year=sample.year, split="validation",
                         predicted_year=r["predicted_year"], correct=r["predicted_year"] == sample.year,
                         views=int(r["views"]), score_kind=r["score_kind"], top_gap=float(r["top_gap"]),
                         **{f"score_{y}": float(r[f"score_{y}"]) for y in YEARS}))
        require(sample.year == origin[sample.sample_id]["true_year"], "Control validation true-year mismatch")
    return rows


def pair_with_b1(arm, rows, origin):
    paired = []
    for r in rows:
        b1 = origin[r["sample_id"]]
        if r["correct"]:
            outcome = "both_correct" if b1["correct"] else "corrected"
        else:
            outcome = "regressed" if b1["correct"] else "both_wrong"
        paired.append(dict(arm=arm, experiment_id=RUNS[arm][0], **r, b1_predicted_year=b1["predicted_year"],
                           b1_correct=b1["correct"], prediction_changed=b1["predicted_year"] != r["predicted_year"],
                           outcome_vs_b1=outcome))
    return paired


def main():
    started = now()
    require(not OUT.exists(), "The E run already has an output directory; preserve the existing execution")
    audit, config, control, samples, reps, views, grouped, c2_rows = preflight()
    print(f"{now()}  Preflight passed: 9/9 B1 labels, maximum score delta 0; fixed 25/9; no historical spectra",
          flush=True)
    OUT.mkdir()
    audit["checked_at"] = now()
    write_json(OUT / "preflight.json", audit)
    training = [s for s in samples if s.split == "train"]
    cohorts = {g: [s for s in training if s.grade == g] for g in GRADES}
    valid = [s for s in samples if s.split == "validation"]
    subjects = {g: [(s.sample_id, s.grade, len(s.scans)) for s in valid if s.grade == g] for g in GRADES}
    source = {p.relative_to(ROOT).as_posix(): hash_file(p) for p in sorted(HERE.glob("*.py"))}
    all_hashes = {**audit["input_sha256"], **source}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    directories = {}
    for arm in CANDIDATES:
        experiment_id, representation, scaling = RUNS[arm]
        directory = OUT / experiment_id
        directory.mkdir()
        directories[arm] = directory
        write_json(directory / "config.json", dict(experiment_id=experiment_id, frozen_at=now(), source_commit=commit,
                   representation=representation, scaling=scaling, seed=SEED, points=8192, segments=64,
                   segment_edges_ppm=np.linspace(.5, 9.5, 65).tolist(),
                   training_ids={g: [s.sample_id for s in cohorts[g]] for g in GRADES},
                   validation_ids={g: [s[0] for s in subjects[g]] for g in GRADES},
                   base_estimator_parameters=config["grade_models"]["YZ"]["fit_parameter_details"],
                   software=audit["versions"], input_and_code_sha256=all_hashes, historical_spectra_access=False))

    qc = [{key: row[key] for key in ("sample_id", "split", "grade", "experiment_id", "replicate_id", "blind_id",
                                     "spectrum_qc_flags", "s1_decision", "s1_pair_id", "s1_pair_flags")}
          for scans in grouped.values() for row in scans]
    write_csv(OUT, "qc_index.csv", qc)
    arrays = {arm: {g: (features([reps[s.sample_id] for s in cohorts[g]], arm),
                        features([reps[s[0]] for s in subjects[g]], arm)) for g in GRADES} for arm in RUNS}
    loo, ranks, finished_loo = {}, [], {}
    for arm in RUNS:
        loo[arm] = []
        for grade in GRADES:
            predictions, fold_ranks = leave_one_out(arm, grade, cohorts[grade], arrays[arm][grade][0])
            loo[arm].extend(predictions)
            ranks.extend(fold_ranks)
        require(len(loo[arm]) == len({r["sample_id"] for r in loo[arm]}) == 25, f"{arm}: incomplete LOIO")
        if arm in directories:
            write_csv(directories[arm], "loo_predictions.csv", loo[arm])
        finished_loo[arm] = now()
        print(f"{now()}  {arm}: 25 leave-one-identity-out predictions saved", flush=True)
    write_csv(OUT, "E_LOO_RESULTS.csv", [r for rows in loo.values() for r in rows])
    write_csv(OUT, "loo_coefficient_ranks.csv", ranks)
    review_windows(OUT, training, reps, views, grouped, ranks, c2_rows)
    require(all(hash_file(ROOT / path) == sha for path, sha in all_hashes.items()), "Frozen data or code changed")
    print(f"{now()}  Training-only window review saved; fitting the fixed models", flush=True)

    logs, raw_hashes = {}, {}
    for arm, directory in directories.items():
        log = fit_and_freeze_queries(arm, directory, cohorts, arrays, subjects)
        raw_hashes[arm] = hash_file(directory / "validation_predictions_before_scoring.csv")
        logs[arm] = dict(grade_models=log, loo_finished_at=finished_loo[arm], predictions_written_at=now())
    write_json(OUT / "validation_lock.json", dict(frozen_at=now(), fixed_validation_ids=audit["fixed_validation_ids"],
                                                   label_free_prediction_sha256=raw_hashes, scoring_batches=1))

    truth = {s.sample_id: s for s in valid}
    origin = {row["sample_id"]: row for row in control["predictions"]}
    validation = {"B1": control["predictions"], **{arm: score_frozen(dir_, raw_hashes[arm], truth, origin)
                                                     for arm, dir_ in directories.items()}}
    paired = {arm: pair_with_b1(arm, rows, origin) for arm, rows in validation.items()}
    outcomes = {arm: evaluate_gate(arm, validation, loo, paired[arm]) for arm in CANDIDATES}
    fixed_metrics, fixed_matrix = metrics(validation, "validation")
    loo_metrics, loo_matrix = metrics(loo, "train_loio")
    write_csv(OUT, "E_COMPARISON.csv", fixed_metrics + loo_metrics)
    write_csv(OUT, "E_PREDICTIONS.csv", [r for rows in paired.values() for r in rows])
    write_csv(OUT, "confusion_matrices.csv", fixed_matrix + loo_matrix)
    write_json(OUT / "decision_checks.json", outcomes)
    for arm, directory in directories.items():
        write_csv(directory, "validation_predictions.csv", paired[arm])
        write_json(directory / "training_log.json", dict(experiment_id=RUNS[arm][0], **logs[arm],
                   completed_at=now(), validation_batch_no=1, qc_index="../qc_index.csv", findings=outcomes[arm],
                   output_sha256={p.name: hash_file(p) for p in sorted(directory.iterdir())}))
    require(all(hash_file(ROOT / path) == sha for path, sha in all_hashes.items()), "Read-only artifact was changed")
    write_json(OUT / "execution_log.json", dict(started_at=started, completed_at=now(), source_commit=commit,
               input_and_code_sha256=all_hashes, loo_order=list(RUNS), candidate_order=list(CANDIDATES),
               fixed_validation_scoring_batches=1, historical_spectra_read=0, dmso_spectra_read=0,
               output_sha256={p.relative_to(OUT).as_posix(): hash_file(p) for p in sorted(OUT.rglob("*")) if p.is_file()}))
    print(f"{now()}  Single fixed validation batch complete", flush=True)
    for r in fixed_metrics:
        if r["grade"] == "ALL":
            print(f"{r['arm']}: {r['correct']}/{r['n']}  Macro-F1={r['macro_f1']:.6f}", flush=True)


if __name__ == "__main__":
    main()
