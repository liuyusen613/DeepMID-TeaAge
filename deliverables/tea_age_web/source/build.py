"""Build the standalone HTML with local D2O reference models."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[2]
sys.path.insert(0, str(REPO))

from grouped_tea_age import ROOT, cohort, parameters
from grouped_tea_age import pairs
from run_adjacent_year_tuning import training_views
from run_augmented_grouped import labels, load_training_repeats, unit_peak
from run_augmented_spectral_baseline import differences, fingerprint, model_for
from run_grouped_training_trend import load_holdout
from run_reference_library import fit_matcher


def verify_examples(directory, ledger, names, grades, years, held, model_specs, matchers, fp):
    directory.mkdir(parents=True, exist_ok=True)
    checks = []
    for grade, model in model_specs.items():
        index = next(i for i in held if grades[i] == grade)
        # Use one real scan, which is the format a user supplies to the page.
        row = next(row for row in ledger if row["candidate_group"] == names[index] and row["status"] == "included")
        raw = ROOT / "data_processed" / "D2O_FLAT" / row["directory"] / "pdata/1"
        proc = parameters(raw / "procs")
        size = int(proc["SI"])
        dtype = ("<" if int(proc["BYTORDP"]) == 0 else ">") + {"0": "i4", "2": "f8"}[proc["DTYPP"]]
        values = np.fromfile(raw / "1r", dtype=dtype, count=size)
        axis = float(proc["OFFSET"]) - np.arange(size) * float(proc["SW_p"]) / float(proc["SF"]) / size
        np.savetxt(directory / f"{grade}.csv", np.column_stack((axis, values)), delimiter=",",
                   header="ppm,intensity", comments="", fmt="%.12g")
        from grouped_tea_age import spectrum

        feature = fingerprint(unit_peak(spectrum(raw))[None, :], 64)[0]
        references = np.array([r["feature"] for r in model["references"]])
        pairs = differences(np.repeat(feature[None, :], len(references), axis=0), references)
        scores = matchers[grade].predict_proba(pairs)[:, 1]
        checks.append(dict(grade=grade, sample=names[index], true_year=years[index],
                           feature=feature.tolist(), scores={
                               year: float(np.mean([s for s, r in zip(scores, model["references"])
                                                   if r["year"] == year]))
                               for year in ("1Y", "3Y", "7Y")}))
    (directory / "expected.json").write_text(json.dumps(checks), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir", type=Path)
    parser.add_argument("--rule", type=Path, default=REPO / "result/tea_age_prediction_blend/selected_rule.json")
    args = parser.parse_args()
    ledger, names, means = cohort()
    grades, _, years, _ = np.array([name.split("_") for name in names]).T
    held, _ = load_holdout(names)
    training = np.setdiff1d(np.arange(len(names)), held)
    averages = unit_peak(means)
    fp = fingerprint(averages, 64)
    repeats = load_training_repeats(ledger, names, training)
    presets, tuned, matchers = {}, {}, {}
    for grade in ("YZ", "MD", "SM"):
        ids = training[grades[training] == grade]
        matcher = fit_matcher(averages, repeats, grades, years, ids)
        matchers[grade] = matcher
        scaler, regressor = matcher.steps[0][1], matcher.steps[1][1]
        presets[grade] = dict(format="deepmid-tea-age-reference-v1", preprocessing="d2o-grid-baseline-v1",
                              solvent="D2O", grade=grade, center=scaler.mean_.tolist(),
                              scale=scaler.scale_.tolist(), coefficients=regressor.coef_[0].tolist(),
                              intercept=float(regressor.intercept_[0]),
                              training=dict(source="project", optimizer="lbfgs",
                                            averagedRepeats=True, augmentedPairs=True, regularizationC=.03),
                              references=[
                                  dict(year=str(years[i]), feature=fp[i].tolist()) for i in ids
                              ])
        links = pairs(ids, grades)
        views = training_views(averages, repeats, links)[64]
        alternative = model_for(.1).fit(np.vstack(views), np.tile(labels(years, links), len(views)))
        tuned_scaler, tuned_regressor = alternative.steps[0][1], alternative.steps[1][1]
        tuned[grade] = dict(presets[grade], center=tuned_scaler.mean_.tolist(), scale=tuned_scaler.scale_.tolist(),
                            coefficients=tuned_regressor.coef_[0].tolist(), intercept=float(tuned_regressor.intercept_[0]),
                            training=dict(source="adjacent_tuned", optimizer="lbfgs", spectralBins=64,
                                          averagedRepeats=True, augmentedViews=36, regularizationC=.1))
        print(f"{grade}: {len(ids)} reference samples")
    template = (SOURCE / "page.html").read_text(encoding="utf-8")
    auto_rule = json.loads(args.rule.read_text(encoding="utf-8"))
    html = (template.replace("/*@@ENGINE@@*/", (SOURCE / "engine.js").read_text(encoding="utf-8"))
            .replace("/*@@UI@@*/", (SOURCE / "ui.js").read_text(encoding="utf-8"))
            .replace("/*@@PRESETS@@*/", json.dumps(presets, separators=(",", ":")))
            .replace("/*@@TUNED@@*/", json.dumps(tuned, separators=(",", ":")))
            .replace("/*@@AUTO_RULE@@*/", json.dumps(auto_rule, separators=(",", ":"))))
    (SOURCE.parent / "index.html").write_text(html, encoding="utf-8")
    if args.verify_dir:
        verify_examples(args.verify_dir, ledger, names, grades, years, held, presets, matchers, fp)


if __name__ == "__main__":
    main()
