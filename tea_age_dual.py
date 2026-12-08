"""Train and compare the webpage and DeepMID on the same physical white teas."""

import argparse
import csv
import itertools
import json
import os
import random
import subprocess
from pathlib import Path

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np

from tea_age_cohort import (
    GRADES, PROJECT_INDEX, ROOT, WEB, YEARS, grade_code, load_samples, representative,
    scan_hashes, spectrum, web_feature,
)


FORMAT = "deepmid-tea-age-dual-v1"
SEED = 42
YEAR_PAIRS = tuple(itertools.combinations(YEARS, 2))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_web(data):
    process = subprocess.run(
        ["node", str(ROOT / "tea_age_route_a.cjs"), str(WEB)],
        input=json.dumps(data), capture_output=True, encoding="utf-8", check=False,
    )
    if process.returncode:
        raise ValueError(process.stderr.strip())
    return json.loads(process.stdout)


def query_features(samples, curves):
    return [dict(sample_id=s.sample_id, grade=s.grade, feature=web_feature(curves[s.sample_id])) for s in samples]


def aggregate(references, scores):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("The DeepMID model returned a non-finite match score.")
    scores = {year: float(scores[[ref["year"] == year for ref in references]].mean()) for year in YEARS}
    return dict(predicted_year=max(scores, key=scores.get), scores=scores)


def rank_cnn(model, curves, references, queries, predict):
    all_curves = np.vstack((curves, queries)).astype(np.float32)
    pairs = np.array(list(itertools.product(range(len(curves), len(all_curves)), range(len(curves)))))
    scores = predict(model, all_curves, pairs).reshape(len(queries), len(curves))
    return [aggregate(references, row) for row in scores], scores


def pair_pools(training):
    by_year = {year: [i for i, sample in enumerate(training) if sample.year == year] for year in YEARS}
    same = [list(itertools.combinations(by_year[year], 2)) for year in YEARS]
    cross = [list(itertools.product(by_year[a], by_year[b])) for a, b in YEAR_PAIRS]
    return same + cross


def validation_metrics(grade, step, references, validation, predictions, scores):
    from sklearn.metrics import roc_auc_score

    hits = sum(prediction["predicted_year"] == sample.year for sample, prediction in zip(validation, predictions))
    actual_years = np.array([s.year for s in validation])
    reference_years = np.array([ref["year"] for ref in references])
    expected = actual_years[:, None] == reference_years[None, :]
    rows = []
    for first, second in YEAR_PAIRS:
        years = (first, second)
        select = np.isin(actual_years, years)[:, None] & np.isin(reference_years, years)[None, :]
        label, score = expected[select], scores[select]
        matched = score >= 0.5
        rows.append(dict(grade=grade, steps=step, year_pair=f"{first}/{second}",
                         same_correct=int((matched & label).sum()), same_total=int(label.sum()),
                         cross_correct=int((~matched & ~label).sum()), cross_total=int((~label).sum()),
                         auc=float(roc_auc_score(label, score)),
                         age_correct=hits, age_total=len(validation)))
    return rows


def fit_grade(grade, training, validation, references, curves, scans, checkpoints, seed, perturb, output,
              progress=None):
    from grouped_tea_age import build_deepmid, tf
    from run_augmented_grouped import augment, predict

    seed_all = getattr(tf.keras.utils, "set_random_seed", None)
    if seed_all:
        seed_all(seed)
    else:
        random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_deepmid(8192)
    templates = pair_pools(training)
    targets = np.array([1, 1, 1, 0, 0, 0], dtype=np.float32)
    reference_curves = np.stack([curves[s.sample_id] for s in training]).astype(np.float32)
    query_curves = np.stack([curves[s.sample_id] for s in validation])
    rows, best_weights, best_step, best_score = [], None, None, (-1, -1)
    for step in range(1, checkpoints[-1] + 1):
        pairs = np.array([pool[rng.integers(len(pool))] for pool in templates])
        reverse = rng.random(len(pairs)) < .5
        pairs[reverse] = pairs[reverse, ::-1]
        if perturb:
            views = [scans[training[i].sample_id] for i in pairs.ravel()]
            views = np.stack([view[rng.integers(len(view))] for view in views]).astype(np.float32)
            batch = augment(views, rng).reshape(len(pairs), 2, -1)
        else:
            batch = reference_curves[pairs]
        model.train_on_batch([batch[:, 0, :, None], batch[:, 1, :, None]], targets)
        if step in checkpoints:
            predictions, scores = rank_cnn(model, reference_curves, references, query_curves, predict)
            metrics = validation_metrics(grade, step, references, validation, predictions, scores)
            rows.extend(metrics)
            merits = (metrics[0]["age_correct"], float(np.mean([row["auc"] for row in metrics])))
            if merits > best_score:
                best_weights, best_step, best_score = model.get_weights(), step, merits
            print(f"{grade} step {step}: validation {merits[0]}/{len(validation)}, macro AUC {merits[1]:.4f}", flush=True)
            if progress is not None:
                progress(step, merits[0], len(validation))
    model.set_weights(best_weights)
    model.save_weights(str(output / f"{grade}.weights.h5"))
    np.save(output / f"{grade}.references.npy", reference_curves, allow_pickle=False)
    for row in rows:
        row["selected"] = row["steps"] == best_step
    return best_step, rows


def dataset(args):
    return load_samples(args.manifest or PROJECT_INDEX, project=args.manifest is None)


def fit(args):
    samples = [s for s in dataset(args) if s.split in {"train", "validation"}]
    training = [s for s in samples if s.split == "train"]
    validation = [s for s in samples if s.split == "validation"]
    for grade in GRADES:
        for year in YEARS:
            n_train = sum((s.grade, s.year) == (grade, year) for s in training)
            n_val = sum((s.grade, s.year) == (grade, year) for s in validation)
            if n_train < 2 or not n_val:
                raise ValueError(f"{grade} {year} needs at least two training teas and one validation tea.")
    hashes = scan_hashes(samples)
    scans = {s.sample_id: [spectrum(file) for file in s.scans] for s in samples}
    curves = {key: representative(views) for key, views in scans.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    references = {grade: [dict(sample_id=s.sample_id, year=s.year) for s in training if s.grade == grade]
                  for grade in GRADES}
    web_references = {grade: [dict(ref, feature=web_feature(curves[ref["sample_id"]])) for ref in refs]
                      for grade, refs in references.items()}
    web = run_web(dict(references=web_references, queries=[]))["models"]
    rows, selection = [], {}
    for grade in GRADES:
        selection[grade], metrics = fit_grade(
            grade, [s for s in training if s.grade == grade], [s for s in validation if s.grade == grade],
            references[grade], curves, scans, args.steps, args.seed, not args.no_augmentation, args.out,
        )
        rows.extend(metrics)
        write_json(args.out / f"{grade}.web.json", web[grade])
    write_csv(args.out / "validation_pairs.csv", rows)
    write_csv(args.out / "development_samples.csv", [
        dict(sample_id=s.sample_id, grade=s.grade, year=s.year, split=s.split, scans=len(s.scans)) for s in samples
    ])
    from DeepMID_TeaAge import tf

    write_json(args.out / "bundle.json", dict(
        format=FORMAT, solvent="D2O", nucleus="1H", input_points=8192, preprocessing="d2o-grid-baseline-v1",
        tensorflow=tf.__version__, project_split=args.manifest is None, split_seed=SEED, training_seed=args.seed,
        checkpoints=args.steps, selected_steps=selection, augmentation=not args.no_augmentation,
        selection="Validation age correct, then mean pair AUC, then earliest step",
        references=references, development_hashes=hashes,
    ))


def from_bundle(directory):
    bundle = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
    if bundle.get("format") != FORMAT:
        raise ValueError(f"Incompatible model bundle: {directory}")
    return bundle


def predict_grade(directory, bundle, grade, queries):
    from DeepMID_TeaAge import build_deepmid
    from run_augmented_grouped import predict

    references = bundle["references"][grade]
    curves = np.load(directory / f"{grade}.references.npy", allow_pickle=False)
    model = build_deepmid(bundle["input_points"])
    model.load_weights(str(directory / f"{grade}.weights.h5"))
    return rank_cnn(model, curves, references, queries, predict)[0]


def one(args):
    bundle = from_bundle(args.bundle)
    grade = grade_code(args.grade.strip())
    curve = representative([spectrum(path) for path in args.spectra])
    result = predict_grade(args.bundle, bundle, grade, [curve])[0]
    result = dict(grade=grade, tea=GRADES[grade], solvent="D2O", **result)
    if args.out:
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def score_report(rows, routes, output):
    summary = []
    matrices = []
    for route in routes:
        for grade in ("ALL", *GRADES):
            subset = [row for row in rows if grade == "ALL" or row["grade"] == grade]
            if not subset:
                continue
            counts = {(actual, predicted): 0 for actual, predicted in itertools.product(YEARS, repeat=2)}
            for row in subset:
                counts[row["true_year"], row[f"{route}_predicted_year"]] += 1
            correct = sum(counts[year, year] for year in YEARS)
            summary.append(dict(route=route, grade=grade, correct=correct, total=len(subset), accuracy=correct / len(subset),
                                one_as_three=counts["1Y", "3Y"], three_as_one=counts["3Y", "1Y"]))
            matrices.extend(dict(route=route, grade=grade, true_year=actual, predicted_year=predicted, count=count)
                            for (actual, predicted), count in counts.items())
    write_csv(output / "summary.csv", summary)
    write_csv(output / "confusion.csv", matrices)


def prediction_columns(route, prediction, scores):
    return {f"{route}_predicted_year": prediction, **{f"{route}_score_{year}": scores[year] for year in YEARS}}


def evaluate(args):
    bundle = from_bundle(args.bundle)
    samples = [s for s in dataset(args) if s.split == "test"]
    if not samples:
        raise ValueError("The manifest has no test teas.")
    hashes = scan_hashes(samples)
    dev = bundle["development_hashes"]
    if set(dev) & set(hashes) or {h for h in itertools.chain.from_iterable(dev.values())} & {
        h for h in itertools.chain.from_iterable(hashes.values())
    }:
        raise ValueError("A test tea ID or spectrum also belongs to training or validation.")
    curves = {s.sample_id: representative([spectrum(file) for file in s.scans]) for s in samples}
    web_models = {grade: json.loads((args.bundle / f"{grade}.web.json").read_text(encoding="utf-8")) for grade in GRADES}
    for grade, model in web_models.items():
        if [{k: r[k] for k in ("sample_id", "year")} for r in model["references"]] != bundle["references"][grade]:
            raise ValueError(f"Route A and B reference IDs differ for {grade}.")
    try:
        project_test_ids = {s.sample_id for s in load_samples(PROJECT_INDEX, project=True) if s.split == "test"}
    except FileNotFoundError:
        project_test_ids = set()
    test_ids = {s.sample_id for s in samples}
    exact_historical = test_ids == project_test_ids
    if args.historical_web and not exact_historical:
        raise ValueError("Historical replay requires exactly the 18 indexed project test teas.")
    web = run_web(dict(models=web_models, queries=query_features(samples, curves), historical=args.historical_web))
    cnn = {}
    for grade in GRADES:
        group = [s for s in samples if s.grade == grade]
        if group:
            values = predict_grade(args.bundle, bundle, grade, [curves[s.sample_id] for s in group])
            cnn.update({s.sample_id: value for s, value in zip(group, values)})
    rows, historical = [], []
    for sample, baseline in zip(samples, web["predictions"]):
        first, deep = baseline["route_a"], cnn[sample.sample_id]
        row = dict(sample_id=sample.sample_id, grade=sample.grade, true_year=sample.year)
        rows.append(dict(row, **prediction_columns("route_a", first[0]["year"], {p["year"]: p["score"] for p in first}),
                         **prediction_columns("route_b", deep["predicted_year"], deep["scores"])))
        if args.historical_web:
            replay = baseline["historical_web"]
            historical.append(dict(row, **prediction_columns("historical_web", replay[0]["year"],
                                                              {p["year"]: p["score"] for p in replay})))
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "predictions.csv", rows)
    score_report(rows, ("route_a", "route_b"), args.out)
    study = "historical_exploratory" if test_ids & project_test_ids else "registered_holdout"
    write_json(args.out / "evaluation.json", dict(study=study, bundle=str(args.bundle.resolve()), test_hashes=hashes))
    if historical:
        write_csv(args.out / "historical_web_replay.csv", historical)
        write_json(args.out / "historical_web_summary.json", dict(
            historical_reported_correct=15, historical_reported_total=18,
            replay_correct=sum(row["true_year"] == row["historical_web_predicted_year"] for row in historical),
            replay_total=len(historical),
        ))
    print(f"Exported {len(rows)} paired results to {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Use the CPU when the installed CUDA/cuDNN is incompatible.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="Fit three grade models and the matching webpage baselines.")
    train.add_argument("--manifest", type=Path)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--steps", type=int, nargs="+", default=[100, 300, 600])
    train.add_argument("--seed", type=int, default=SEED)
    train.add_argument("--no-augmentation", action="store_true")
    train.set_defaults(run=fit)
    predict = commands.add_parser("predict", help="Predict a known-grade D2O tea from one or more repeat CSVs.")
    predict.add_argument("--bundle", type=Path, required=True)
    predict.add_argument("--grade", required=True)
    predict.add_argument("--spectra", type=Path, nargs="+", required=True)
    predict.add_argument("--out", type=Path)
    predict.set_defaults(run=one)
    test = commands.add_parser("evaluate", help="Score paired tests with the frozen models.")
    test.add_argument("--manifest", type=Path)
    test.add_argument("--bundle", type=Path, required=True)
    test.add_argument("--out", type=Path, required=True)
    test.add_argument("--historical-web", action="store_true")
    test.set_defaults(run=evaluate)
    args = parser.parse_args()
    if args.command == "fit":
        args.steps = sorted(set(args.steps))
        if args.steps[0] < 1 or args.seed < 0:
            parser.error("Training steps must be positive and seed must be non-negative.")
    try:
        if args.cpu:
            from DeepMID_TeaAge import tf

            tf.config.set_visible_devices([], "GPU")
        args.run(args)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
