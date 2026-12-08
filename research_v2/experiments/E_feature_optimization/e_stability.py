"""Descriptive review of the three prespecified windows, using training identities only."""

from collections import Counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from e_pipeline import GRADES, YEARS, proportions, require
from prepare_dataset import write_csv, write_json

WINDOWS = {"YZ": (14, (("3Y", "1Y"), ("7Y", "3Y"))),
           "MD": (47, (("3Y", "1Y"), ("3Y", "7Y"))),
           "SM": (24, (("3Y", "7Y"), ("3Y", "1Y")))}
DOMAINS = {"20221013": "Fuzhou", "20221024": "Fuding"}


def describe(values):
    return dict(n=len(values), median=float(np.median(values)), mean=float(np.mean(values)),
                minimum=float(min(values)), maximum=float(max(values)))


def comparison(rows, later, earlier):
    values = [[r["sqrt_p"] for r in rows if r["year"] == year] for year in (later, earlier)]
    counts = [len(group) for group in values]
    delta = float(np.median(values[0]) - np.median(values[1])) if all(counts) else None
    return delta, counts


def plot_windows(path, sample_rows):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, (grade, (segment, _)) in zip(axes, WINDOWS.items(), strict=True):
        rows = [r for r in sample_rows if r["grade"] == grade]
        for domain, marker, color, offset in (("Fuzhou", "o", "#1d6a72", -0.10),
                                                ("Fuding", "s", "#a65b27", 0.10)):
            subset = [r for r in rows if r["domain"] == domain]
            ax.scatter([YEARS.index(r["year"]) + offset for r in subset], [r["sqrt_p"] for r in subset],
                       marker=marker, color=color, s=37, label=domain, alpha=.85)
        ax.scatter(range(3), [np.median([r["sqrt_p"] for r in rows if r["year"] == year]) for year in YEARS],
                   marker="_", color="#24272a", s=190, label="Median")
        ax.set_xticks(range(3), labels=("1 year", "3 years", "7 years"))
        ax.set(title=f"{grade} segment {segment} (n={len(rows)})", ylabel="Square root of area fraction")
        ax.grid(axis="y", alpha=.20)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def review_windows(out, training, reps, views, grouped, ranks, c2_rows):
    require(len(training) == 25 and all(s.split == "train" for s in training), "Window review must be training-only")
    c2 = {(r["grade"], int(r["segment"])): r for r in c2_rows}
    sample_rows, pairs, deltas, summaries = [], [], [], []
    for grade in GRADES:
        segment, contrasts = WINDOWS[grade]
        idx = segment - 1
        subjects = [s for s in training if s.grade == grade]
        rows, grade_pairs = [], []
        coefficients = np.stack([np.sqrt(proportions(reps[s.sample_id])) for s in subjects])
        for sample, vector in zip(subjects, coefficients, strict=True):
            scans = sorted(grouped[sample.sample_id], key=lambda r: r["replicate_id"])
            dates = {r["experiment_id"].split("/")[0] for r in scans}
            require(len(dates) == 1 and dates <= DOMAINS.keys(), f"Unexpected domain for {sample.sample_id}")
            domain = DOMAINS[dates.pop()]
            rows.append(dict(sample_id=sample.sample_id, grade=grade, segment=segment, year=sample.year,
                             domain=domain, views=len(scans), sqrt_p=float(vector[idx])))
            if len(scans) == 2:
                a, b = [float(np.sqrt(proportions(views[r["experiment_id"]])[idx])) for r in scans]
                grade_pairs.append(dict(sample_id=sample.sample_id, grade=grade, segment=segment,
                                        year=sample.year, domain=domain, pair_id=scans[0]["s1_pair_id"],
                                        rep1_experiment=scans[0]["experiment_id"], rep2_experiment=scans[1]["experiment_id"],
                                        rep1_sqrt_p=a, rep2_sqrt_p=b, abs_diff=abs(a - b)))
        sample_rows.extend(rows)
        pairs.extend(grade_pairs)
        domain_counts = {domain: dict(Counter(r["year"] for r in rows if r["domain"] == domain))
                         for domain in DOMAINS.values()}
        contrast_summary = []
        for later, earlier in contrasts:
            full, _ = comparison(rows, later, earlier)
            fold_values = []
            for row in rows:
                value, counts = comparison([r for r in rows if r is not row], later, earlier)
                require(value is not None, "No training observations in a prespecified leave-one contrast")
                fold_values.append(value)
                deltas.append(dict(grade=grade, segment=segment, left_out=row["sample_id"], contrast=f"{later}-{earlier}",
                                   n_left=counts[0], n_right=counts[1], median_difference=value))
            by_domain = {}
            for domain in DOMAINS.values():
                value, counts = comparison([r for r in rows if r["domain"] == domain], later, earlier)
                by_domain[domain] = dict(delta=value, n_left=counts[0], n_right=counts[1])
            contrast_summary.append(dict(contrast=f"{later}-{earlier}", full_delta=full,
                                         loo_same_direction=sum(bool(np.sign(d) == np.sign(full)) for d in fold_values),
                                         loo_zero=sum(d == 0 for d in fold_values), loo_n=len(fold_values),
                                         loo_min=min(fold_values), loo_max=max(fold_values), domains=by_domain))
        partners = []
        for other in np.flatnonzero(np.ptp(coefficients, axis=0) > 0):
            if other != idx:
                r = float(np.corrcoef(coefficients[:, idx], coefficients[:, other])[0, 1])
                if abs(r) >= .90:
                    partners.append(dict(segment=int(other + 1), pearson_r=r))
        top = {arm: sum(row["in_top_8"] for row in ranks if row["arm"] == arm and row["grade"] == grade
                         and row["segment"] == segment) for arm in ("B1", "E1", "E2", "E3")}
        previous = c2[(grade, segment)]
        require(top["B1"] == int(previous["loo_top8_count"]) and len(partners) == int(previous["high_abs_r_partners"]),
                f"C2 diagnostic does not reproduce for {grade} segment {segment}")
        summaries.append(dict(grade=grade, segment=segment, ppm_low=float(previous["ppm_low"]),
                              ppm_high=float(previous["ppm_high"]), c2_bh_q=float(previous["bh_q"]),
                              domain_counts=domain_counts, by_year={year: describe([r["sqrt_p"] for r in rows
                                                                                    if r["year"] == year]) for year in YEARS},
                              contrasts=contrast_summary, pair_absolute_difference=describe([r["abs_diff"] for r in grade_pairs]),
                              loo_top8=top, loo_n=len(rows), high_abs_pearson_partners=partners))
    require(len(pairs) == 23, "Technical-pair coverage changed in the window review")
    write_csv(out, "training_window_values.csv", sample_rows)
    write_csv(out, "training_window_technical_pairs.csv", pairs)
    write_csv(out, "training_window_loo_contrasts.csv", deltas)
    write_json(out / "training_window_summary.json", summaries)
    plot_windows(out / "training_window_distributions.png", sample_rows)
