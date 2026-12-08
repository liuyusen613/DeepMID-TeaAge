"""Run the frozen D1 alignment experiment on the A-stage D2O development cache."""

from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "A_B_baseline"))
from run_baseline import as_groups, load_development, model_for, now, predict_row, summarize
from prepare_dataset import OUT as BASE, ROOT, hash_file, read_csv, read_json, require, write_csv, write_json
from tea_age_cohort import GRADES, GRID, WATER, YEARS, representative, web_feature


def unit_centered(values):
    centered = values - values.mean()
    norm = np.linalg.norm(centered)
    return centered / norm if norm > 0 and np.isfinite(norm) else None


def pearson(left, right):
    a, b = unit_centered(left), unit_centered(right)
    require(a is not None and b is not None, "Undefined training-pair Pearson correlation")
    return float(np.clip(a @ b, -1, 1))


def shift_curve(curve, ppm, shift):
    shifted = np.interp(ppm - shift, ppm, curve, left=0, right=0)
    shifted[WATER] = 0
    return shifted


def align(curve, ppm, mask, target, shifts, tie_atol):
    coordinates = ppm[mask]
    correlations = np.full(len(shifts), np.nan)
    for i, shift in enumerate(shifts):
        values = unit_centered(np.interp(coordinates - shift, ppm, curve))
        if values is not None:
            correlations[i] = np.clip(target @ values, -1, 1)

    best_shift, best_score, at_boundary = None, None, False
    applied, aligned, status = 0.0, curve, "undefined_match"
    if np.isfinite(correlations).any():
        best = int(np.nanargmax(correlations))
        best_score = float(correlations[best])
        if np.count_nonzero(np.isclose(correlations, best_score, atol=tie_atol, rtol=0)) > 1:
            status = "tied_match"
        else:
            best_shift = float(shifts[best])
            at_boundary = best in (0, len(shifts) - 1)
            if best_score <= 0:
                status = "nonpositive_match"
            else:
                candidate = shift_curve(curve, ppm, best_shift)
                if candidate.max() <= 0:
                    status = "no_usable_signal"
                else:
                    applied, aligned, status = best_shift, candidate, "matched"
    zero = correlations[len(shifts) // 2]
    zero_score = float(zero) if np.isfinite(zero) else None
    return aligned, dict(applied_shift_ppm=applied, best_shift_ppm=best_shift,
                         best_at_boundary=at_boundary, match_status=status,
                         template_r_before=zero_score, template_r_best=best_score,
                         template_r_after=best_score if status == "matched" else zero_score)


def align_split(rows, views, ppm, mask, target, shifts, tie_atol):
    curves, records = {}, []
    for row in rows:
        experiment = row["experiment_id"]
        curves[experiment], result = align(views[experiment], ppm, mask, target, shifts, tie_atol)
        metadata = {key: row[key] for key in ("sample_id", "split", "experiment_id", "replicate_id",
                                               "blind_id", "spectrum_qc_flags", "s1_pair_id", "s1_pair_flags")}
        records.append({**metadata, **result})
    return curves, records


def training_pairs(records, views, aligned, mask):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["sample_id"]].append(row)
    require(len(grouped) == 25 and Counter(map(len, grouped.values())) == {1: 2, 2: 23},
            "Unexpected training parallel structure")
    pairs = []
    for sample_id, members in sorted(grouped.items()):
        if len(members) == 1:
            continue
        left, right = sorted(members, key=lambda row: row["replicate_id"])
        a, b = left["experiment_id"], right["experiment_id"]
        require(left["s1_pair_id"] == right["s1_pair_id"] and left["s1_pair_id"],
                f"Missing frozen pair ID for {sample_id}")
        before = pearson(views[a][mask], views[b][mask])
        after = pearson(aligned[a][mask], aligned[b][mask])
        pairs.append(dict(sample_id=sample_id, s1_pair_id=left["s1_pair_id"],
                          experiment_rep1=a, experiment_rep2=b, s1_pair_flags=left["s1_pair_flags"],
                          shift_rep1_ppm=left["applied_shift_ppm"], shift_rep2_ppm=right["applied_shift_ppm"],
                          pearson_before=before, pearson_after=after, pearson_delta=after - before))
    return pairs


def paired_predictions(samples, original, aligned, control, control_config, protocols, work):
    archive = {row["sample_id"]: row for row in control["predictions"]}
    original_features = {key: web_feature(curve) for key, curve in original.items()}
    features = {key: web_feature(curve) for key, curve in aligned.items()}
    comparison, d1_predictions, grades = [], [], {}
    for grade in GRADES:
        train, valid = as_groups(samples, grade)
        expected = control_config["grade_models"][grade]
        require([s.sample_id for s in train] == expected["train_ids"] and
                [s.sample_id for s in valid] == expected["validation_ids"], f"B1 split changed for {grade}")
        estimator = model_for("B1", protocols["seed"])
        require(all(estimator.get_params()[key] == value for key, value in expected["fit_parameter_details"].items()),
                f"B1 model parameters changed for {grade}")

        b1 = joblib.load(BASE / expected["saved_model"])
        b1_test = np.asarray([original_features[s.sample_id] for s in valid])
        archived = [archive[s.sample_id] for s in valid]
        require(np.array_equal(b1.predict(b1_test), [r["predicted_year"] for r in archived]),
                f"Archived B1 predictions did not reproduce for {grade}")
        expected_scores = [[r[f"score_{year}"] for year in b1.classes_] for r in archived]
        score_delta = float(np.max(np.abs(b1.decision_function(b1_test) - expected_scores)))
        require(score_delta <= 1e-12, f"Archived B1 scores did not reproduce for {grade}")

        x = np.asarray([features[s.sample_id] for s in train])
        fit = estimator.fit(x, [s.year for s in train])
        test = np.asarray([features[s.sample_id] for s in valid])
        predictions = fit.predict(test)
        scores = fit.decision_function(test)
        model_file = work / f"{grade}.joblib"
        joblib.dump(fit, model_file)
        saved = joblib.load(model_file)
        require(np.array_equal(fit.named_steps["svc"].dual_coef_, saved.named_steps["svc"].dual_coef_),
                f"Saved coefficients changed for {grade}")
        kept = int(fit.named_steps["variance"].get_support().sum())
        grades[grade] = dict(train_ids=expected["train_ids"], validation_ids=expected["validation_ids"],
                             features_after_constant_filter=kept, b1_max_decision_score_delta=score_delta,
                             model_sha256=hash_file(model_file), fit_parameters=expected["fit_parameter_details"],
                             svm_fit_status=int(fit.named_steps["svc"].fit_status_),
                             svm_iterations=fit.named_steps["svc"].n_iter_.tolist())
        for sample, predicted, score, base in zip(valid, predictions, scores, archived, strict=True):
            row = predict_row(sample, str(predicted), dict(zip(fit.classes_, score, strict=True)), base["score_kind"])
            require(row["true_year"] == base["true_year"] and row["views"] == base["views"],
                    f"B1 and D1 sample metadata differ for {sample.sample_id}")
            d1_predictions.append(row)
            comparison.append(dict(sample_id=sample.sample_id, grade=grade, true_year=sample.year, views=row["views"],
                                   prespecified=sample.sample_id in protocols["prespecified_validation_cases"],
                                   b1_predicted_year=base["predicted_year"], d1_predicted_year=row["predicted_year"],
                                   b1_correct=base["correct"], d1_correct=row["correct"],
                                   prediction_changed=base["predicted_year"] != row["predicted_year"],
                                   b1_top_gap=base["top_gap"], d1_top_gap=row["top_gap"],
                                   **{f"{prefix}_score_{year}": result[f"score_{year}"]
                                      for prefix, result in (("b1", base), ("d1", row)) for year in YEARS}))
    require(len(comparison) == len(archive) == 9, "Wrong paired validation denominator")
    return comparison, d1_predictions, grades


def metrics_table(control, d1):
    rows = []
    for group in ("ALL", *GRADES):
        before, after = (summarize([r for r in data if group in ("ALL", r["grade"])]) for data in (control, d1))
        rows.append(dict(group=group, n=before["n"],
                         **{f"{arm}_{metric}": result[metric] for arm, result in (("b1", before), ("d1", after))
                            for metric in ("correct", "accuracy", "macro_f1", "balanced_accuracy")},
                         macro_f1_delta=after["macro_f1"] - before["macro_f1"]))
    return rows


def plot_training(work, pairs, scans, limit):
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
    before = [r["pearson_before"] for r in pairs]
    after = [r["pearson_after"] for r in pairs]
    lo = min(min(before), min(after)) - 0.05
    ax.plot([lo, 1], [lo, 1], ls="--", color="#78838b", lw=1)
    ax.scatter(before, after, color="#096b73", alpha=0.82)
    ax.set(xlabel="Pearson r before alignment", ylabel="Pearson r after alignment",
           xlim=(lo, 1.02), ylim=(lo, 1.02), title=f"Training technical pairs (n={len(pairs)})", aspect="equal")
    hist.hist([r["applied_shift_ppm"] for r in scans], bins=np.linspace(-limit, limit, 17), color="#496ea3")
    hist.axvline(0, color="#454545", lw=1)
    hist.set(xlabel="Applied displacement (ppm)", ylabel="Technical spectra",
             title=f"Training displacement (n={len(scans)})")
    fig.savefig(work / "training_alignment.png", dpi=180)
    plt.close(fig)


def main():
    started, timer = now(), perf_counter()
    protocol_file = HERE / "protocol.json"
    protocol = read_json(protocol_file)
    config_file = BASE / "model_configs" / f"{protocol['control']}.json"
    control_file = BASE / "run_results" / f"{protocol['control']}.json"
    require(hash_file(config_file) == protocol["control_config_sha256"] and
            hash_file(control_file) == protocol["control_result_sha256"], "Frozen B1 archive changed")
    baseline = read_json(config_file)
    control = read_json(control_file)
    require(control["config_sha256"] == hash_file(config_file) and
            control["seed"] == baseline["random_seed"] == protocol["seed"], "Frozen control metadata mismatch")

    data_file, manifest, cache = (BASE / name for name in ("data_version.json", "development_manifest.csv",
                                                           "development_curves.npz"))
    paths = [data_file, manifest, cache, config_file, control_file, protocol_file, Path(__file__).resolve(),
             BASE / "run_baseline.py", BASE / "prepare_dataset.py", ROOT / "tea_age_cohort.py", ROOT / "tea_age_metadata.py"]
    for grade in GRADES:
        entry = baseline["grade_models"][grade]
        path = BASE / entry["saved_model"]
        require(hash_file(path) == entry["model_sha256"], f"Frozen B1 model changed for {grade}")
        paths.append(path)
    hashes = {path.relative_to(ROOT).as_posix(): hash_file(path) for path in paths}
    require(hashes[data_file.relative_to(ROOT).as_posix()] == baseline["data_version_sha256"] and
            hashes[(BASE / "run_baseline.py").relative_to(ROOT).as_posix()] == baseline["runner_sha256"],
            "Frozen data credential or B1 runner changed")
    for path in (BASE / "prepare_dataset.py", ROOT / "tea_age_cohort.py", ROOT / "tea_age_metadata.py"):
        key = path.relative_to(ROOT).as_posix()
        require(hashes[key] == baseline["source_files"][key], f"Frozen B1 dependency changed: {key}")

    data, samples, original, _ = load_development()
    require(all(data[key] == baseline[key] for key in ("dataset_manifest_sha256", "development_manifest_sha256",
                                                       "development_cache_sha256")), "B1 data versions differ")
    rows = read_csv(manifest)
    train_rows = [r for r in rows if r["split"] == "train"]
    valid_rows = [r for r in rows if r["split"] == "validation"]
    train_ids = sorted({r["sample_id"] for r in train_rows})
    valid_ids = sorted({r["sample_id"] for r in valid_rows})
    require((len(train_rows), len(valid_rows)) == (48, 17) and len(rows) == 65 and
            train_ids == baseline["train_ids"] and valid_ids == baseline["validation_ids"] and
            all(r["solvent"] == "D2O" and r["pulse_sequence"] == "noesygppr1d" for r in rows),
            "Unexpected D2O development cohort")
    for key in ("experiment_id", "sha256", "raw_sha256"):
        require(len({r[key] for r in rows}) == 65 and all(r[key] for r in rows), f"Invalid scan identity: {key}")
    with np.load(cache, allow_pickle=False) as cached:
        ppm = cached["ppm"]
        views = {str(key): curve for key, curve in zip(cached["experiment_ids"], cached["views"], strict=True)}
    require(np.array_equal(ppm, GRID[:-1]) and all(np.isfinite(v).all() and v.min() >= 0 and
            v.max() == 1 and np.all(v[WATER] == 0) for v in views.values()), "Invalid frozen B1 scan grid or intensities")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(row["experiment_id"])
    require(all(np.array_equal(representative([views[key] for key in grouped[sample_id]]), curve)
                for sample_id, curve in original.items()), "Unaligned representative does not reproduce B1")

    limit, step = protocol["search_limit_ppm"], protocol["search_step_ppm"]
    count = round(limit / step)
    require(np.isclose(count * step, limit, atol=1e-15, rtol=0), "Shift step does not divide limit")
    shifts = np.linspace(-limit, limit, 2 * count + 1)
    guard = limit + (ppm[1] - ppm[0])
    mask = ((ppm >= ppm[0] + guard) & (ppm <= ppm[-1] - guard) &
            ((ppm < 4.5 - guard) | (ppm > 5.1 + guard)))
    template = np.median(np.stack([original[key] for key in train_ids]), axis=0)
    target = unit_centered(template[mask])
    require(target is not None, "Training template is constant")
    output = HERE / "results"
    require(not output.exists(), f"Results are already archived at {output}")

    with TemporaryDirectory(prefix=".d1-", dir=HERE) as scratch:
        work = Path(scratch) / "results"
        work.mkdir()
        print(f"{started}  Frozen protocol SHA-256 {hash_file(protocol_file)}", flush=True)
        np.savez_compressed(work / "training_template.npz", ppm=ppm, template=template,
                            nonwater_search_mask=mask, train_ids=np.asarray(train_ids), candidate_shifts_ppm=shifts)
        train_aligned, train_scan_rows = align_split(train_rows, views, ppm, mask, target, shifts, protocol["tie_atol"])
        pairs = training_pairs(train_scan_rows, views, train_aligned, mask)
        write_csv(work, "training_pairs.csv", pairs)
        plot_training(work, pairs, train_scan_rows, limit)
        print(f"{now()}  Training-only template and {len(pairs)} technical-pair diagnostics saved", flush=True)

        valid_aligned, valid_scan_rows = align_split(valid_rows, views, ppm, mask, target, shifts, protocol["tie_atol"])
        aligned_views = train_aligned | valid_aligned
        aligned = {key: representative([aligned_views[scan] for scan in scans]) for key, scans in grouped.items()}
        require(all(np.isfinite(curve).all() and curve.max() == 1 and np.all(curve[WATER] == 0)
                    for curve in aligned.values()), "Invalid aligned representative")
        paired, predictions, fit_records = paired_predictions(samples, original, aligned, control, baseline, protocol, work)
        metrics = metrics_table(control["predictions"], predictions)
        write_csv(work, "scan_shifts.csv", train_scan_rows + valid_scan_rows)
        write_csv(work, "validation_predictions.csv", paired)
        write_csv(work, "validation_metrics.csv", metrics)

        before = [r["pearson_before"] for r in pairs]
        after = [r["pearson_after"] for r in pairs]
        delta = np.subtract(after, before)
        diag = dict(pair_count=len(pairs), pearson_median_before=float(np.median(before)),
                    pearson_median_after=float(np.median(after)), median_paired_delta=float(np.median(delta)),
                    improved=int((delta > protocol["tie_atol"]).sum()),
                    worsened=int((delta < -protocol["tie_atol"]).sum()),
                    effectively_equal=int((np.abs(delta) <= protocol["tie_atol"]).sum()))
        for name, scans in (("train", train_scan_rows), ("validation", valid_scan_rows)):
            displacements = [row["applied_shift_ppm"] for row in scans]
            diag[name] = dict(scans=len(scans), match_status=dict(Counter(r["match_status"] for r in scans)),
                              at_boundary=sum(abs(s) == limit for s in displacements),
                              zero_shift=sum(s == 0 for s in displacements),
                              median_shift_ppm=float(np.median(displacements)),
                              median_abs_shift_ppm=float(np.median(np.abs(displacements))))
        require(all(hash_file(ROOT / key) == sha for key, sha in hashes.items()), "Input or code changed during D1")
        write_json(work / "training_log.json", dict(
            experiment_id=protocol["experiment_id"], started_at=started, completed_at=now(),
            elapsed_seconds=round(perf_counter() - timer, 3),
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            versions={"python": platform.python_version(), **{name: version(name) for name in
                       ("numpy", "scipy", "scikit-learn", "joblib", "matplotlib")}},
            input_and_code_sha256=hashes, fixed_train_ids=train_ids, fixed_validation_ids=valid_ids,
            dataset_manifest_sha256_from_frozen_credential=data["dataset_manifest_sha256"],
            historical_spectra_read=0, dmso_spectra_read=0, validation_protocol_variants=1,
            guarded_grid_points=int(mask.sum()), grid_step_ppm=float(ppm[1] - ppm[0]),
            training_diagnostic=diag, grade_models=fit_records, validation_metrics=metrics,
            output_sha256={p.name: hash_file(p) for p in sorted(work.iterdir())}))
        work.rename(output)
    print(f"{now()}  D1 validation complete: {metrics[0]['d1_correct']}/9, Macro-F1={metrics[0]['d1_macro_f1']:.6f}",
          flush=True)


if __name__ == "__main__":
    main()
