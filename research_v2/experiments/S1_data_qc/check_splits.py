"""Check prospective S1 fold feasibility without fitting a model."""

from collections import Counter
from itertools import combinations
import json

from sklearn.model_selection import StratifiedKFold

from freeze_inputs import OUT, PROVENANCE, ROLES, read_csv, verify, write_csv, write_json

CELLS = [f"{g}/{year}Y" for g in ("YZ", "MD", "SM") for year in (1, 3, 7)]
SEEDS = (42, 137, 2026)


def support(sample_ids, labels):
    counts = Counter(labels[i] for i in sample_ids)
    return {cell: counts[cell] for cell in CELLS}


def compare(train, valid, labels):
    left = support(train, labels)
    right = support(valid, labels)
    verify(not (set(train) & set(valid)), "Cross-fold identity found")
    return dict(train=list(train), validation=list(valid), train_cell_counts=left, validation_cell_counts=right,
                no_train_cells=[c for c, n in left.items() if n == 0],
                no_validation_cells=[c for c, n in right.items() if n == 0],
                inadequate_positive_pair_cells=[c for c, n in left.items() if n < 2],
                eligible_positive_pair_counts={c: n*(n-1)//2 for c, n in left.items()})


def split(ids, labels, folds, seed):
    strategy = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    y = [labels[i] for i in ids]
    return [([ids[i] for i in left], [ids[i] for i in right]) for left, right in strategy.split(ids, y)]


def main():
    snapshot = json.loads((OUT / "data_snapshot.json").read_text(encoding="utf8"))
    reg = read_csv(PROVENANCE / "registered_identities.csv")
    labels = {r["sample_id"]: f'{r["tea_type"]}/{r["age_year"]}Y' for r in reg}
    meta = read_csv(PROVENANCE / "blind_id_key.csv")
    members = snapshot["fixed_membership"]
    dev = sorted(set(members["train"]) | set(members["validation"]))
    historical = set(members["test"])
    fixed = compare(members["train"], members["validation"], labels)
    for k, v in snapshot["intersections"].items():
        verify(not any(v.values()), f"Frozen overlap: {k}")
    outer_results = []
    all_inner = []
    for seed in SEEDS:
        repeat = {"seed": seed, "outer_folds": []}
        for n_outer, (left, right) in enumerate(split(dev, labels, 3, seed), 1):
            outer = compare(left, right, labels)
            verify(not ((set(left) | set(right)) & historical), "Historical sample in development")
            outer["inner_folds"] = []
            for n_inner, (tr, va) in enumerate(split(left, labels, 2, seed+n_outer), 1):
                inner = compare(tr, va, labels)
                verify(not ((set(tr) | set(va)) & set(right)), "Outer held-out sample in inner fold")
                inner["fold"] = n_inner
                outer["inner_folds"].append(inner)
                all_inner.append(inner)
            outer["fold"] = n_outer
            repeat["outer_folds"].append(outer)
        verify(Counter(i for f in repeat["outer_folds"] for i in f["validation"]) == Counter(dev), "Invalid outer coverage")
        outer_results.append(repeat)
    all_outer = [f for repeat in outer_results for f in repeat["outer_folds"]]
    combined = [r for r in meta if r["split"] in ROLES]
    dist = []
    dmo = read_csv(PROVENANCE / "dmso_comparison_manifest.csv")
    for cell in CELLS:
        cohort = [r for r in combined if labels[r["sample_id"]] == cell]
        contrast = [r for r in dmo if labels[r["sample_id"]] == cell]
        row = dict(cell=cell, registered=sum(v == cell for v in labels.values()), primary_ids=len({r["sample_id"] for r in cohort}),
                   primary_scans=len(cohort), dmso_ids=len({r["sample_id"] for r in contrast}), dmso_scans=len(contrast),
                   development_ids=sum(labels[i] == cell for i in dev))
        row.update({f"{role}_ids": sum(labels[i] == cell for i in members[role]) for role in ROLES})
        dist.append(row)
    write_csv(OUT, "sample_distribution.csv", dist)
    write_json(OUT / "split_check.json", dict(
        experiment_id="S1_data_qc", unit="sample_id", overlap_with_historical_inside_dev=0,
        split_sizes={role: len(members[role]) for role in ROLES}, fixed_cell_counts={role:support(members[role], labels) for role in ROLES},
        scan_split_counts=Counter(r["split"] for r in meta), historical_test_membership=sorted(historical),
        old_round1_overlap=snapshot["legacy_round1_dev_overlap"], cross_set_intersections=snapshot["intersections"],
        developer_cell_counts=support(dev, labels), val_minimum_developer_count=3,
        fixed_25_9_pair_design=fixed,
        outer_fold_membership=outer_results, outer_fold_total=len(all_outer), inner_fold_total=len(all_inner),
        outer_train_all_classes=sum(not f["no_train_cells"] for f in all_outer),
        outer_valid_all_classes=sum(not f["no_validation_cells"] for f in all_outer),
        inner_train_all_classes=sum(not f["no_train_cells"] for f in all_inner),
        inner_valid_all_classes=sum(not f["no_validation_cells"] for f in all_inner),
        outer_pair_feasible_count=sum(not f["inadequate_positive_pair_cells"] for f in all_outer),
        inner_pair_feasible_count=sum(not f["inadequate_positive_pair_cells"] for f in all_inner),
        alternative="Keep approved 25/9 fixed design for tuning the pair model; an outer-only fixed-parameter analysis needs preregistration. Do not replace true samples with replicate scans.",
        common_production_lot_status="unknown; no usable field in current register",
        prospective_folds_only=True,
    ))


if __name__ == "__main__":
    main()
