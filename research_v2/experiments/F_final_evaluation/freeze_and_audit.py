"""Freeze the archived B1 and reconcile historical identities without reading holdout spectra."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from shutil import copyfile
import platform
import subprocess
import sys

import joblib
import numpy as np

OUT = Path(__file__).resolve().parent
AB = OUT.parent / "A_B_baseline"
S1 = OUT.parent / "S1_data_qc"
ROOT = OUT.parents[2]
sys.path.insert(0, str(AB))
from prepare_dataset import hash_file, read_csv, read_json, require, write_csv, write_json
from run_baseline import load_development, summarize
from tea_age_cohort import GRADES, GRID, YEARS, web_feature


def verify(path, digest):
    require(hash_file(path) == digest, f"SHA-256 mismatch: {path}")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def collect_audit(data, credential):
    manifest = AB / "dataset_manifest.csv"
    development = AB / "development_manifest.csv"
    legacy_file = ROOT / "sample_audit/historical_split_membership.csv"
    split_file = S1 / "split_check.json"
    qc_file = S1 / "qc_protocol.json"
    qc_pair_file = S1 / "qc_pairs.csv"
    verify(manifest, data["dataset_manifest_sha256"])
    verify(development, data["development_manifest_sha256"])
    full = read_csv(manifest)
    dev = read_csv(development)
    roles = {role: [row for row in full if row["split"] == role] for role in ("train", "validation", "test")}
    members = {role: {r["sample_id"] for r in rows} for role, rows in roles.items()}
    require({k: sorted(v) for k, v in members.items()} == data["fixed_membership"], "Fixed member lists differ")
    require({k: len(v) for k, v in roles.items()} == {"train": 48, "validation": 17, "test": 35},
            "Unexpected manifest role counts")
    require(dev == [r for r in full if r["split"] != "test"], "Development manifest differs from non-test rows")
    require(all(r["solvent"] == "D2O" and r["pulse_sequence"] == "noesygppr1d" for r in full), "Unexpected spectrum type")
    intersections = {}
    for first, second in combinations(roles, 2):
        intersections[f"{first}/{second}"] = {key: len({row[key] for row in roles[first]} &
                                                        {row[key] for row in roles[second]})
                                                for key in ("sample_id", "sha256", "raw_sha256")}
    require(intersections == data["intersections"] and all(not any(v.values()) for v in intersections.values()),
            "Current manifest has overlapping identities or spectrum digests")
    require(all(len({r[key] for r in full if r[key]}) == 100 for key in ("experiment_id", "sha256", "raw_sha256")),
            "Missing or duplicate acquisition identifiers")
    s1_split = read_json(split_file)
    require(set(s1_split["historical_test_membership"]) == members["test"], "S1 historical membership differs")
    cells = Counter((r["grade"], r["year"], r["sample_id"]) for r in roles["test"])
    require(Counter((g, y) for g, y, _ in cells) == {(g, y): 2 for g in GRADES for y in YEARS},
            "Unexpected historical nine-cell counts")

    historical = members["test"]
    old = read_csv(legacy_file)
    legacy = {}
    direct = {}
    for study in ("legacy_d2o", "legacy_d2o_v2"):
        train = [row for row in old if row["study"] == study and row["split"] == "train"]
        test = {row["sample_id"] for row in old if row["study"] == study and row["split"] == "test"}
        old_train_ids = {row["sample_id"] for row in train}
        matching = {(row["experiment_id"], row["raw_sha256"], row["processed_sha256"]) for row in train}
        hit = [r for r in roles["test"] if (r["experiment_id"], r["raw_sha256"], r["sha256"]) in matching]
        direct[study] = Counter(r["sample_id"] for r in hit)
        legacy[study] = dict(train_identity_overlap=len(historical & old_train_ids),
                             test_identity_overlap=len(historical & test),
                             current_holdout_scans_in_legacy_train=len(hit),
                             holdout_identities_with_exact_scan_match=len(direct[study]))
    historical_archives = {
        "dual_round1": ("tea_age_dual_round1/holdout/predictions.csv", "sample_id"),
        "web_preset_replay": ("tea_age_dual_round1/holdout/historical_web_replay.csv", "sample_id"),
        "adjacent_tuning_evaluation": ("tea_age_adjacent_tuning/holdout_predictions.csv", "sample"),
        "blend_evaluation": ("tea_age_prediction_blend/holdout_predictions.csv", "sample"),
        "browser_fixed_evaluation": ("tea_age_browser_robustness/predictions.csv", "sample"),
    }
    archive_sets = {}
    paths = [manifest, development, credential, legacy_file, split_file, qc_file, qc_pair_file]
    for name, (value, id_key) in historical_archives.items():
        path = ROOT / "result" / value
        rows = read_csv(path)
        if name == "browser_fixed_evaluation":
            rows = [r for r in rows if r["experiment"] == "browser_original_holdout"]
        archive_sets[name] = {r[id_key] for r in rows}
        paths.append(path)
    refs_file = ROOT / "result/tea_age_reference_library/sample_splits.csv"
    refs = read_csv(refs_file)
    other_fold_refs = {r["sample"] for r in refs if r["fold"] != "historical" and r["role"] == "reference"}
    grouped_file = ROOT / "result/tea_age_grouped/ledger.csv"
    effects_ids = {r["candidate_group"] for r in read_csv(grouped_file) if r["status"] == "included"}
    paths.extend((refs_file, grouped_file, ROOT / "grouped_tea_age.py", ROOT / "实验日志.md",
                  ROOT / "run_adjacent_year_tuning.py", ROOT / "run_prediction_blend.py",
                  ROOT / "tea_age_dual.py", ROOT / "sample_audit/data_leakage_check.md",
                  OUT.parent / "C_feature_optimization/NEXT_STAGE_DECISION.md"))
    by_blind = {r["blind_id"]: r for r in full}
    pilot = [by_blind[q] for qs in read_json(qc_file)["pilot_ids"].values() for q in qs]
    pair_roles = Counter()
    for pair in read_csv(qc_pair_file):
        left, right = (by_blind[pair[key]] for key in ("blind_rep1", "blind_rep2"))
        require(left["sample_id"] == right["sample_id"] and left["split"] == right["split"], "S1 pair isolation mismatch")
        pair_roles[left["split"]] += 1
    pilot_test = {r["sample_id"] for r in pilot if r["split"] == "test"}
    rows = [dict(sample_id=key, development_overlap=key in (members["train"] | members["validation"]),
                 current_holdout_spectra=sum(r["sample_id"] == key for r in roles["test"]),
                 legacy_d2o_train_exact_scans=direct["legacy_d2o"][key],
                 legacy_d2o_v2_train_exact_scans=direct["legacy_d2o_v2"][key],
                 grouped_effects_input=key in effects_ids, reference_in_other_legacy_folds=key in other_fold_refs,
                 s1_qc_anchor_pilot=key in pilot_test,
                 **{name: key in values for name, values in archive_sets.items()}) for key in sorted(historical)]
    return rows, dict(status="blocked_for_independent_final_evaluation", unit="sample_id",
                      identity_and_scan_counts={role: dict(identities=len(members[role]), spectra=len(items))
                                                for role, items in roles.items()},
                      current_manifest_intersections=intersections, historical_cells_supported=9,
                      historical_samples_per_cell=2, current_holdout_vs_legacy_training=legacy,
                      historical_evaluation_identity_overlap={name: len(historical & ids) for name, ids in archive_sets.items()},
                      historical_overlap_with_other_reference_folds=len(historical & other_fold_refs),
                      grouped_supervised_descriptive_effects_identity_overlap=len(historical & effects_ids),
                      s1_anchor_pilot_spectra_by_role=dict(Counter(r["split"] for r in pilot)),
                      s1_anchor_pilot_historical_identities=len(pilot_test), s1_technical_pairs_by_role=dict(pair_roles),
                      this_stage_holdout_spectra_read=0, this_stage_holdout_predictions=0,
                      sources_sha256={relative(p): hash_file(p) for p in paths})


def main():
    config_out = OUT / "FINAL_MODEL_CONFIG.json"
    require(not config_out.exists(), "A frozen F configuration already exists")
    source_config = AB / "model_configs/B1_seed42.json"
    source_result = AB / "run_results/B1_seed42.json"
    credential = AB / "data_version.json"
    verify(source_config, "0d6dcc07acbc5743f8a7e71050e120816d71e836a5f064fce770156bf7f5eb32")
    verify(source_result, "602c34ac18010ef4f0a6a7b0d56a14e2bbfff9db9c4668680d001e0ca044e465")
    b1, archive = read_json(source_config), read_json(source_result)
    verify(credential, b1["data_version_sha256"])
    require(archive["config_sha256"] == hash_file(source_config), "Archived B1 configuration mismatch")
    active_sources = [ROOT / "tea_age_cohort.py", ROOT / "tea_age_metadata.py", AB / "prepare_dataset.py"]
    for path in active_sources:
        verify(path, b1["source_files"][relative(path)])
    runner = AB / "run_baseline.py"
    verify(runner, b1["runner_sha256"])
    active_sources.append(runner)
    versions = {"python": platform.python_version(), **{name: version(name) for name in
                ("numpy", "scipy", "scikit-learn", "joblib", "openpyxl")}}
    require(all(versions[k] == b1["versions"][k] for k in ("python", "numpy", "scipy", "scikit-learn", "joblib")),
            "Numerical dependencies differ from the archived model")

    data, samples, reps, _ = load_development()
    identities, audit = collect_audit(data, credential)
    development_by_id = {s.sample_id: s for s in samples}
    require(len(development_by_id) == 34 and not set(development_by_id).intersection(data["fixed_membership"]["test"]),
            "Historical identities found in development cache")
    require(data["historical_array_exported"] is False and data["cohort_for_models"] == ["train", "validation"],
            "Frozen development cache scope differs")
    require(summarize(archive["predictions"]) == archive["metrics"] and len(archive["predictions"]) == 9,
            "B1 archived metrics differ from its predictions")
    saved_models, parameters, gaps = {}, {}, {}
    for grade in GRADES:
        info = b1["grade_models"][grade]
        model_path = AB / info["saved_model"]
        verify(model_path, info["model_sha256"])
        saved_models[grade] = model_path
        model = joblib.load(model_path)
        require(list(model.named_steps) == ["variance", "scale", "svc"] and list(model.classes_) == list(YEARS),
                f"Archived B1 pipeline steps/classes differ for {grade}")
        settings = model.get_params()
        require(all(settings[key] == value for key, value in info["fit_parameter_details"].items()),
                f"Archived pipeline parameters differ for {grade}")
        expected = [r for r in archive["predictions"] if r["grade"] == grade]
        require([r["sample_id"] for r in expected] == info["validation_ids"] and
                [s.sample_id for s in samples if s.split == "train" and s.grade == grade] == info["train_ids"],
                f"B1 training or validation membership changed for {grade}")
        require(all(development_by_id[r["sample_id"]].year == r["true_year"] and
                    development_by_id[r["sample_id"]].split == "validation" for r in expected),
                f"B1 archived validation metadata changed for {grade}")
        x = np.asarray([web_feature(reps[row["sample_id"]]) for row in expected])
        predictions = model.predict(x)
        old_scores = np.asarray([[r[f"score_{year}"] for year in YEARS] for r in expected])
        gaps[grade] = float(np.max(np.abs(model.decision_function(x) - old_scores)))
        require(np.array_equal(predictions, [r["predicted_year"] for r in expected]) and gaps[grade] <= 1e-12,
                f"B1 archived validation replay differs for {grade}")
        selector, scaler, svc = (model.named_steps[name] for name in ("variance", "scale", "svc"))
        keep = np.flatnonzero(selector.get_support())
        require(int(scaler.n_samples_seen_) == len(info["train_ids"]) and len(keep) == info["model_features"] == 61,
                f"Archived fit dimensions differ for {grade}")
        train_x = np.asarray([web_feature(reps[sid]) for sid in info["train_ids"]])
        require(np.array_equal(keep, np.flatnonzero(np.ptp(train_x, axis=0) > 0)), "Training filter mask differs")
        np.testing.assert_allclose(scaler.mean_, train_x[:, keep].mean(axis=0), rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(scaler.var_, train_x[:, keep].var(axis=0), rtol=1e-12, atol=1e-28)
        parameters[grade] = dict(train_ids=info["train_ids"], validation_ids=info["validation_ids"],
                                 retained_segments_1_based=(keep + 1).tolist(),
                                 scaler_fit_n=int(scaler.n_samples_seen_), scaler_mean=scaler.mean_.tolist(),
                                 scaler_variance_ddof0=scaler.var_.tolist(), scaler_divisor=scaler.scale_.tolist(),
                                 classes=svc.classes_.tolist(), support_counts=svc.n_support_.tolist(),
                                 support_sample_ids=[info["train_ids"][i] for i in svc.support_],
                                 linear_ovo_coef=svc.coef_.tolist(), linear_ovo_intercept=svc.intercept_.tolist(),
                                 fit_parameter_details=info["fit_parameter_details"])

    for name in ("models", "source_snapshot"):
        (OUT / name).mkdir(exist_ok=False)
    sources = {}
    for path in active_sources:
        destination = OUT / "source_snapshot" / path.name
        copyfile(path, destination)
        verify(destination, hash_file(path))
        sources[relative(path)] = dict(snapshot=destination.relative_to(OUT).as_posix(), sha256=hash_file(path))
    models = {}
    for grade, path in saved_models.items():
        destination = OUT / "models" / path.name
        copyfile(path, destination)
        verify(destination, b1["grade_models"][grade]["model_sha256"])
        models[grade] = dict(path=destination.relative_to(OUT).as_posix(), source=relative(path), sha256=hash_file(path))
    copyfile(source_config, OUT / "B1_SOURCE_CONFIG.json")
    copyfile(source_result, OUT / "B1_DEVELOPMENT_VALIDATION_ARCHIVE.json")
    copyfile(credential, OUT / "FROZEN_DATA_VERSION.json")
    write_csv(OUT, "B1_DEVELOPMENT_VALIDATION_PREDICTIONS.csv", archive["predictions"])
    write_json(OUT / "FINAL_MODEL_PARAMETERS.json", parameters)
    write_csv(OUT, "HOLDOUT_IDENTITY_AUDIT.csv", identities)
    write_json(OUT / "HOLDOUT_AUDIT_EVIDENCE.json", audit)
    write_json(config_out, dict(
        frozen_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        model_id="B1_seed42", status="frozen_from_archived_models", training_performed_in_f=False,
        source_commit=b1["source_commit"], current_head=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                                                   cwd=ROOT, text=True).strip(),
        source_worktree_snapshots=sources,
        source_b1_config_sha256=hash_file(source_config), source_b1_result_sha256=hash_file(source_result),
        original_software=b1["versions"], verification_software=versions,
        data_sha256={key: b1[key] for key in ("dataset_manifest_sha256", "development_manifest_sha256",
                                             "development_cache_sha256", "data_version_sha256")},
        development_inputs={"manifest": relative(AB / "development_manifest.csv"),
                            "cache": relative(AB / "development_curves.npz")},
        fixed_train_ids=b1["train_ids"], fixed_validation_ids=b1["validation_ids"], fit_population="original 25 training identities only",
        input_spectra="1D D2O noesygppr1d Bruker pdata/1/1r with paired procs from the frozen manifest",
        preprocessing=dict(alignment=False, interpolation_grid_ppm=[float(GRID[0]), float(GRID[-1])],
                           interpolation_points=len(GRID), modeled_grid_points=len(GRID) - 1,
                           grid_step_ppm=float(GRID[1] - GRID[0]), baseline_percentile=10, baseline_window_points=129,
                           negative_values_clipped_to_zero=True, water_mask_ppm_closed=[4.5, 5.1],
                           normalize_each_scan_by_peak=True, replicate_aggregation="equal mean per sample_id, then peak normalization"),
        features=dict(bins=64, points_per_bin=128, bin_edges_ppm=GRID[::128].tolist(), intervals="left closed, right open",
                      representation="sqrt(segment nonnegative intensity sum / sum across the 64 segments)"),
        pipeline=["VarianceThreshold(0)", "StandardScaler", "SVC(kernel=linear,C=1,decision_function_shape=ovr,random_state=42)"],
        grade_models=models, fit_state_file="FINAL_MODEL_PARAMETERS.json", num_models=3, class_labels=list(YEARS),
        verification=dict(n_development_validation_predictions=9, max_score_delta_by_grade=gaps,
                          used_archived_models_only=True, metrics=archive["metrics"]),
        holdout=dict(n_identities=18, n_spectra=35, status=audit["status"],
                     audit_evidence="HOLDOUT_AUDIT_EVIDENCE.json", evaluated=False)))
    print(f"Frozen 3 original B1 models, reproduced 9 archived development predictions ({gaps}).", flush=True)
    print(f"Legacy D2O exact matches: {audit['current_holdout_vs_legacy_training']['legacy_d2o']}.", flush=True)
    print(f"Holdout status: {audit['status']}. No held-out spectra or new models.", flush=True)


if __name__ == "__main__":
    main()
