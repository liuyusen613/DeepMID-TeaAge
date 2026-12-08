"""Trace saved TeaAge split memberships to the registered physical samples."""

import json
from collections import defaultdict
from pathlib import Path

from tea_age_metadata import ROOT, WEB, digest, read_csv, relative


def historical_memberships(master, aliases, nominal_group):
    canonical = {row["experiment_id"]: row for row in master}
    rows = []

    def add(study, file, role, source, nominal, alias=None, fold=""):
        alias = alias or {}
        raw = canonical.get(alias.get("experiment_id"), {})
        label_only = alias.get("lineage_status") == "identity_manifest"
        rows.append(dict(
            study=study, fold=fold, split=role, source=relative(file), historical_entry=source,
            nominal_sample_id=nominal, sample_id=nominal if label_only else raw.get("sample_id", ""),
            experiment_id=raw.get("experiment_id", ""), replicate_id=raw.get("replicate_id", ""),
            status=raw.get("parse_status", "identity_manifest" if label_only else "unmapped"),
            lineage_basis=alias.get("lineage_basis", "manifest_sample_id" if label_only else ""),
            canonical_dataset=raw.get("dataset", ""), raw_sha256=alias.get("raw_sha256", ""),
            processed_sha256=alias.get("spectrum_sha256", ""),
            export_sha256=digest(ROOT.parent / source) if source.endswith(".csv") else "",
        ))

    legacy = (
        ("legacy_d2o", "D2O_FLAT", "model/tea_age/holdout_dirs.json"),
        ("legacy_d2o_v2", "D2O_FLAT", "result/tea_age/v2.0/holdout_dirs.json"),
        ("legacy_dmso", "DMSO_FLAT", "model/tea_age_DMSO/holdout_dirs.json"),
        ("legacy_dmso_v1", "DMSO_FLAT", "result/tea_age_DMSO/v1.0/holdout_dirs.json"),
    )
    for study, collection, path in legacy:
        file = ROOT / path
        data = json.loads(file.read_text(encoding="utf-8-sig"))
        for role, key in (("train", "train"), ("test", "holdout")):
            for name in data[key]:
                path_key = relative(ROOT / "data_processed" / collection / name)
                add(study, file, role, path_key, nominal_group(name), aliases.get(path_key))
                rows[-1]["split_seed"] = data.get("seed", "")
                rows[-1]["split_recorded_date"] = data.get("date", "")

    # Retain the logged prediction membership independently of the planned holdout.
    for file in sorted((ROOT / "result").rglob("*holdout_predictions.csv")):
        predictions = read_csv(file)
        if not predictions or not {"R_file", "S_file"} <= predictions[0].keys():
            continue
        collection = "DMSO_FLAT" if "DMSO" in str(file.relative_to(ROOT)) else "D2O_FLAT"
        predicted = {r[k] for r in predictions for k in ("R_file", "S_file")}
        saved_split = file.with_name("holdout_dirs.json")
        primary_study = "legacy_dmso" if collection == "DMSO_FLAT" else "legacy_d2o"
        source_study = {"v1.0": "legacy_dmso_v1", "v2.0": "legacy_d2o_v2"}.get(file.parent.name) if saved_split.is_file() else None
        planned = {Path(r["historical_entry"]).name for r in rows
                   if r["study"] == (source_study or primary_study) and r["split"] == "test"}
        study = f"prediction_log/{file.relative_to(ROOT / 'result').as_posix()}"
        for name in sorted(predicted | planned):
            key = relative(ROOT / "data_processed" / collection / name)
            add(study, file, "test" if name in predicted else "missing_from_predictions",
                key, nominal_group(name), aliases.get(key))
            rows[-1]["corresponding_split"] = source_study or primary_study
            rows[-1]["prediction_membership"] = (
                "matches" if name in predicted and name in planned else "test_log_only" if name in predicted else "planned_only"
            )

    grouped = ROOT / "result/tea_age_grouped/ledger.csv"
    for row in read_csv(grouped):
        if row["main_split"]:
            key = relative(ROOT / "data_processed/D2O_FLAT" / row["directory"])
            add("grouped_d2o", grouped, row["main_split"], key, row["candidate_group"], aliases.get(key))

    web_index = WEB / "样本索引与留出答案.csv"
    web_tests = set()
    web_sources = {}
    for row in read_csv(web_index):
        key = relative(ROOT / "data_processed/D2O_FLAT" / row["来源目录"])
        web_sources[row["样品编号"]] = aliases.get(key)
        role = {"网站训练": "train", "留出测试": "test"}[row["用途"]]
        add("website_64", web_index, role, relative(WEB / row["网站文件"]), row["样品编号"], aliases.get(key))
        if role == "test":
            web_tests.add(row["样品编号"])

    native_index = WEB / "Bruker原生测试/原生测试样品索引.csv"
    native_paths = {Path(key).name: key for key, value in aliases.items() if value["collection"] == "native_web_holdout"}
    for row in read_csv(native_index):
        key = native_paths.get(row["编号"], "")
        if not key:
            key = relative(ROOT / "data_processed/D2O_FLAT" / row["源目录"])
        add("website_native_holdout", native_index, "test", key, nominal_group(row["源目录"]), aliases.get(key))

    dev_file = ROOT / "result/tea_age_dual_round1/models/development_samples.csv"
    web_by_id = {r["nominal_sample_id"]: r for r in rows if r["study"] == "website_64"}
    for row in read_csv(dev_file):
        web_row = web_by_id[row["sample_id"]]
        record = web_sources[row["sample_id"]]
        add("dual_round1", dev_file, row["split"], web_row["historical_entry"], row["sample_id"], record)
    evaluation = ROOT / "result/tea_age_dual_round1/holdout/evaluation.json"
    raw_eval = json.loads(evaluation.read_text(encoding="utf-8"))
    for group in raw_eval["test_hashes"]:
        web_row = web_by_id[group]
        add("dual_round1", evaluation, "test", web_row["historical_entry"], group,
            dict(experiment_id=web_row["experiment_id"], lineage_basis="website_index_and_retained_test_id",
                 spectrum_sha256=web_row["processed_sha256"], raw_sha256=web_row["raw_sha256"]))
        rows[-1]["recorded_export_hash_match"] = rows[-1]["export_sha256"] in raw_eval["test_hashes"][group]

    for study in ("tea_age_paired_solvents", "tea_age_reference_library"):
        file = ROOT / "result" / study / "sample_splits.csv"
        for row in read_csv(file):
            role = {"reference": "train", "unknown": "test"}.get(row["role"], row["role"])
            add(study, file, role, row["sample"], row["sample"], {"lineage_status": "identity_manifest"}, row["fold"])
    return rows, web_tests


def split_summary(memberships):
    studies = defaultdict(list)
    for row in memberships:
        studies[row["study"], row["fold"]].append(row)
    summaries = []
    details = []
    for (study, fold), rows in studies.items():
        def overlaps(key):
            owners = defaultdict(set)
            for r in rows:
                if r[key]:
                    owners[r[key]].add(r["split"])
            return {value: roles for value, roles in owners.items() if len(roles) > 1}

        shares = overlaps("sample_id")
        suspects = overlaps("nominal_sample_id")
        strict_replicates = set()
        for group, roles in shares.items():
            reps = {role: {r["replicate_id"] for r in rows if r["sample_id"] == group and r["split"] == role}
                    for role in roles}
            if any("1" in reps[left] and "2" in reps[right] for left in roles for right in roles if left != right):
                strict_replicates.add(group)
        for key, label in (
            ("sample_id", "same_physical_sample"), ("nominal_sample_id", "same_nominal_sample"),
            ("raw_sha256", "same_fid_or_ser"), ("processed_sha256", "same_1r_or_2rr"),
            ("export_sha256", "same_export_csv"),
        ):
            for value, roles in overlaps(key).items():
                details.extend(dict(study=study, fold=fold, check=label, matched_value=value, roles="/".join(sorted(roles)), **{
                    k: r[k] for k in ("split", "sample_id", "replicate_id", "experiment_id", "historical_entry")
                }) for r in rows if r[key] == value)
        summaries.append(dict(
            study=study, fold=fold, train=sum(r["split"] == "train" for r in rows),
            validation=sum(r["split"] == "validation" for r in rows), test=sum(r["split"] == "test" for r in rows),
            unresolved=sum(not r["sample_id"] for r in rows), nominal_overlap=len(suspects),
            physical_overlap=len(shares), replicate_1_vs_2=len(strict_replicates),
            raw_overlap=len(overlaps("raw_sha256")), spectrum_overlap=len(overlaps("processed_sha256")),
            export_overlap=len(overlaps("export_sha256")), conflicting_source_labels=sum(
                r["status"] in {"identity_conflict", "solvent_conflict", "duplicate_label_conflict"}
                or bool(r["sample_id"] and r["sample_id"] != r["nominal_sample_id"]) for r in rows),
            eligible_primary=sum(r["canonical_dataset"] == "d2o_primary" for r in rows),
            eligible_dmso=sum(r["canonical_dataset"] == "dmso_comparison" for r in rows),
        ))
    return summaries, details
