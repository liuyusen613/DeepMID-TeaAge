"""Frozen input checks and linear SVM pipelines for the approved E comparison."""

from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "A_B_baseline"))
from prepare_dataset import OUT as BASE, ROOT, hash_file, read_csv, read_json, require
from run_baseline import as_groups, load_development, model_for, predict_row, summarize
from tea_age_cohort import GRADES, GRID, WATER, YEARS, representative, web_feature

SEED = 42
RUNS = {
    "B1": ("B1_seed42", "sqrt(p)", "StandardScaler"),
    "E1": ("E1_svm64_relative_area_seed42", "p", "StandardScaler"),
    "E2": ("E2_svm64_log1p_seed42", "log1p(64*p)", "StandardScaler"),
    "E3": ("E3_svm64_pareto_seed42", "sqrt(p)", "Pareto"),
}
APPROVED = {
    "E_STAGE_PLAN.md": "bea7be3f7ed0f4876b70f33ef5c24058e42a1cfdd75a08c98d2b7742c617fadc",
    "E_FEATURE_METHODS.md": "5c544676163cab8dc161759b6bad580987a746820ac9ea4833260ffbeb575ca4",
    "E_VALIDATION_PLAN.md": "16afe495f315747f7a546fe9f61114fc3f9b313066a603be629e6871e3780fe2",
    "E_PRIORITY_AND_DECISION.md": "4c1d3b4736b47b2ade459aa9ba1f9185957e1dab0989e746d1f3812c51eab73e",
}


class ParetoScaler(StandardScaler):
    def fit(self, X, y=None, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        # var_ uses ddof=0. The divisor is sqrt(std), or var**(1/4).
        self.scale_ = np.sqrt(np.sqrt(self.var_))
        require(np.all(np.isfinite(self.scale_) & (self.scale_ > 0)), "Invalid Pareto scale after constant filtering")
        return self


def proportions(curve):
    area = curve.reshape(64, 128).sum(axis=1)
    total = area.sum()
    require(np.isfinite(area).all() and area.min() >= 0 and total > 0, "Invalid 64-bin area vector")
    return area / total


def features(curves, arm):
    p = np.stack([proportions(curve) for curve in curves])
    if arm == "E1":
        return p
    if arm == "E2":
        return np.log1p(64 * p)
    return np.sqrt(p)


def pipeline(arm):
    fit = model_for("B1", SEED)
    if arm == "E3":
        fit.set_params(scale=ParetoScaler())
    return fit


def validate_pipeline(arm, params):
    fit = pipeline(arm)
    actual = fit.get_params()
    require(all(actual[key] == value for key, value in params.items()), f"{arm}: B1 shared settings differ")
    x = np.array([[0., 1., 2.], [0., 2., 4.], [0., 3., 6.]])
    variance = fit.named_steps["variance"].fit(x)
    retained = variance.transform(x)
    scale = fit.named_steps["scale"].fit(retained)
    std = retained.std(axis=0, ddof=0)
    expected = np.sqrt(std) if arm == "E3" else std
    np.testing.assert_allclose(scale.scale_, expected, rtol=1e-15, atol=0)
    np.testing.assert_allclose(scale.mean_, retained.mean(axis=0), rtol=1e-15, atol=0)
    np.testing.assert_allclose(scale.transform([[40., 80.]]), ([[40., 80.]] - scale.mean_) / expected)
    require(int(scale.n_samples_seen_) == 3 and variance.get_support().tolist() == [False, True, True],
            f"{arm}: synthetic train/query isolation check failed")


def preflight():
    version_file = BASE / "data_version.json"
    manifest = BASE / "development_manifest.csv"
    cache = BASE / "development_curves.npz"
    full_manifest = BASE / "dataset_manifest.csv"
    b1_config = BASE / "model_configs/B1_seed42.json"
    b1_result = BASE / "run_results/B1_seed42.json"
    d1 = HERE.parent / "D1_global_alignment"
    c2 = HERE.parent / "C_feature_optimization"
    expected = {HERE / name: sha for name, sha in APPROVED.items()}
    expected.update({
        version_file: "12d5cee437e7306db0933d0852a9075ab2d0a3897f2319a598272750a3d75706",
        b1_config: "0d6dcc07acbc5743f8a7e71050e120816d71e836a5f064fce770156bf7f5eb32",
        b1_result: "602c34ac18010ef4f0a6a7b0d56a14e2bbfff9db9c4668680d001e0ca044e465",
        d1 / "D1_REPORT.md": "2cefd440b4c39bf093174d5a227c6124e904cc8c87ffc5829d40da52f968d617",
        d1 / "results/training_log.json": "aae53c84557815c4d783d665941c77f0369cec89a814ef03eba636aff210c44a",
    })
    for path, sha in expected.items():
        require(hash_file(path) == sha, f"Frozen archive changed: {path.name}")
    data, config, control = (read_json(path) for path in (version_file, b1_config, b1_result))
    for path, key in ((manifest, "development_manifest_sha256"), (cache, "development_cache_sha256"),
                      (full_manifest, "dataset_manifest_sha256")):
        expected[path] = data[key]
        require(data[key] == config[key], f"B1/A data credential mismatch for {path.name}")
    expected[BASE / "run_baseline.py"] = config["runner_sha256"]
    for path in (BASE / "prepare_dataset.py", ROOT / "tea_age_cohort.py", ROOT / "tea_age_metadata.py"):
        expected[path] = config["source_files"][path.relative_to(ROOT).as_posix()]
    for grade, entry in config["grade_models"].items():
        expected[BASE / entry["saved_model"]] = entry["model_sha256"]
    expected.update({d1 / "results" / path: sha for path, sha in
                     read_json(d1 / "results/training_log.json")["output_sha256"].items()})
    c2_effects = c2 / "c2_feature_effects.csv"
    expected[c2_effects] = hash_file(c2_effects)
    inputs = {path.relative_to(ROOT).as_posix(): hash_file(path) for path in expected}
    require(all(inputs[path.relative_to(ROOT).as_posix()] == sha for path, sha in expected.items()),
            "Frozen inputs, B1 models or D1 outputs changed")
    versions = {"python": platform.python_version(), **{name: version(name) for name in
                ("numpy", "scipy", "scikit-learn", "joblib", "matplotlib")}}
    require(all(versions.get(key) == config["versions"][key] for key in
                ("python", "numpy", "scipy", "scikit-learn", "joblib")), "B1 numerical environment differs")
    require(control["config_sha256"] == expected[b1_config] and config["random_seed"] == control["seed"] == SEED,
            "B1 run identity mismatch")

    _, samples, reps, _ = load_development()
    rows = read_csv(manifest)
    members = data["fixed_membership"]
    require({k: len(v) for k, v in members.items()} == {"train": 25, "validation": 9, "test": 18},
            "Unexpected fixed membership")
    require(all(not any(overlap.values()) for overlap in data["intersections"].values()),
            "Frozen groups share identities or acquisition hashes")
    require(Counter(r["split"] for r in rows) == {"train": 48, "validation": 17} and
            all(r["solvent"] == "D2O" and r["pulse_sequence"] == "noesygppr1d" for r in rows),
            "Unexpected D2O development scan counts")
    require(not ({r["sample_id"] for r in rows} & set(members["test"])), "Historical identity in development manifest")
    for key in ("experiment_id", "sha256", "raw_sha256"):
        require(len({r[key] for r in rows}) == 65 and all(r[key] for r in rows), f"Shared or absent {key}")

    with np.load(cache, allow_pickle=False) as frozen:
        require(np.array_equal(frozen["ppm"], GRID[:-1]), "Cached grid differs from B1")
        views = dict(zip(frozen["experiment_ids"].astype(str), frozen["views"], strict=True))
    require(len(views) == 65 and all(v.shape == (8192,) and np.isfinite(v).all() and v.min() >= 0 and
            v.max() == 1 and not v[WATER].any() for v in views.values()), "Bad cached technical view")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sample_id"]].append(row)
    require(Counter((g[0]["split"], len(g)) for g in grouped.values()) ==
            {("train", 1): 2, ("train", 2): 23, ("validation", 1): 1, ("validation", 2): 8},
            "Unexpected technical replicate grouping")
    for sample in samples:
        scans = grouped[sample.sample_id]
        require(all((r["split"], r["grade"], r["year"]) == (sample.split, sample.grade, sample.year) for r in scans),
                f"Conflicting technical replicates for {sample.sample_id}")
        if len(scans) == 2:
            pair_ids = {r["s1_pair_id"] for r in scans}
            require({r["replicate_id"] for r in scans} == {"1", "2"} and len(pair_ids) == 1 and "" not in pair_ids,
                    f"Invalid S1 technical pair for {sample.sample_id}")
        curve = reps[sample.sample_id]
        require(np.array_equal(curve, representative([views[r["experiment_id"]] for r in scans])),
                f"Representative does not match equal-weight technical views: {sample.sample_id}")
        require(np.array_equal(np.sqrt(proportions(curve)), web_feature(curve)),
                f"B1 feature does not reproduce: {sample.sample_id}")

    archived = {row["sample_id"]: row for row in control["predictions"]}
    require(len(archived) == 9 and summarize(control["predictions"]) == control["metrics"], "B1 archive metrics disagree")
    b1_deltas = {}
    for grade in GRADES:
        train, valid = as_groups(samples, grade)
        entry = config["grade_models"][grade]
        require([s.sample_id for s in train] == entry["train_ids"] and [s.sample_id for s in valid] == entry["validation_ids"],
                f"B1 role lists differ for {grade}")
        x, y = features([reps[s.sample_id] for s in train], "B1"), [s.year for s in train]
        query = features([reps[s.sample_id] for s in valid], "B1")
        stored = joblib.load(BASE / entry["saved_model"])
        refit = model_for("B1", SEED).fit(x, y)
        expected_scores = [[archived[s.sample_id][f"score_{year}"] for year in YEARS] for s in valid]
        expected_predictions = [archived[s.sample_id]["predicted_year"] for s in valid]
        require(all(archived[s.sample_id]["true_year"] == s.year and archived[s.sample_id]["views"] == len(s.scans)
                    for s in valid), f"Archived B1 labels or views differ for {grade}")
        b1_deltas[grade] = {}
        for name, fitted in (("archived_model", stored), ("deterministic_refit", refit)):
            require(np.array_equal(fitted.classes_, YEARS) and np.array_equal(fitted.predict(query), expected_predictions),
                    f"B1 {name} predictions differ for {grade}")
            diff = float(np.max(np.abs(fitted.decision_function(query) - expected_scores)))
            require(diff <= 1e-12, f"B1 {name} scores differ for {grade}: {diff}")
            b1_deltas[grade][name] = diff
        for arm in RUNS:
            validate_pipeline(arm, entry["fit_parameter_details"])

    test_p = np.full(64, 1 / 64)
    for arm, wanted in (("E1", test_p), ("E2", np.full(64, np.log(2))), ("E3", np.sqrt(test_p))):
        np.testing.assert_allclose(features([np.ones(8192)], arm)[0], wanted, rtol=1e-15, atol=0)
    audit = dict(status="passed", versions=versions, input_sha256=inputs, fixed_train_ids=members["train"],
                 fixed_validation_ids=members["validation"], training_scans=48, validation_scans=17,
                 training_pairs=23, validation_pairs=8, historical_identity_exclusion_checked=18,
                 historical_spectra_read=0, dmso_spectra_read=0, baseline_matches=9,
                 baseline_max_decision_score_delta_by_grade=b1_deltas,
                 fit_isolation="sample-local representation; scaler and filter fitted on the training matrix only")
    return audit, config, control, samples, reps, views, grouped, read_csv(c2_effects)


def fit_training(arm, x, y):
    require(len(x) == len(y) and len(x) > 0 and set(y) == set(YEARS), f"{arm}: missing training class")
    fit = pipeline(arm).fit(x, y)
    support = fit.named_steps["variance"].get_support()
    scale = fit.named_steps["scale"]
    retained = x[:, support]
    require(np.array_equal(support, np.ptp(x, axis=0) > 0) and int(scale.n_samples_seen_) == len(x) and
            fit.named_steps["svc"].fit_status_ == 0, f"{arm}: invalid filter, fit count, or convergence")
    np.testing.assert_allclose(scale.mean_, retained.mean(axis=0), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(scale.var_, retained.var(axis=0, ddof=0), rtol=1e-12, atol=1e-28)
    return fit


def scoring_without_labels(fit, x, subjects):
    predictions = fit.predict(x)
    scores = fit.decision_function(x)
    require(np.array_equal(fit.classes_, YEARS) and np.isfinite(scores).all(), "Invalid validation scores")
    return [dict(sample_id=sample_id, grade=grade, views=views, predicted_year=str(year),
                 score_kind="SVM_ovr_decision_score", top_gap=float(np.diff(np.sort(values)[-2:])[0]),
                 **{f"score_{label}": float(v) for label, v in zip(YEARS, values, strict=True)})
            for (sample_id, grade, views), year, values in zip(subjects, predictions, scores, strict=True)]


def leave_one_out(arm, grade, train, x):
    labels = np.array([s.year for s in train])
    predictions, ranks = [], []
    for index, sample in enumerate(train):
        keep = np.arange(len(train)) != index
        fit = fit_training(arm, x[keep], labels[keep])
        year = str(fit.predict(x[index:index + 1])[0])
        values = fit.decision_function(x[index:index + 1])[0]
        row = predict_row(sample, year, dict(zip(YEARS, values, strict=True)), "SVM_ovr_decision_score")
        row.update(arm=arm, experiment_id=RUNS[arm][0], split="train_loio",
                   train_ids="|".join(s.sample_id for s in train if s.sample_id != sample.sample_id),
                   **{f"train_n_{year}": int(np.count_nonzero(labels[keep] == year)) for year in YEARS})
        predictions.append(row)
        support = fit.named_steps["variance"].get_support()
        coefficient = np.zeros(64)
        coefficient[support] = np.sqrt(np.mean(np.square(fit.named_steps["svc"].coef_), axis=0))
        order = np.argsort(-coefficient, kind="stable")
        ranks.extend(dict(arm=arm, grade=grade, left_out=sample.sample_id, segment=int(idx + 1),
                          rank=rank, coefficient_rms=float(coefficient[idx]), in_top_8=rank <= 8)
                     for rank, idx in enumerate(order, 1))
    return predictions, ranks
