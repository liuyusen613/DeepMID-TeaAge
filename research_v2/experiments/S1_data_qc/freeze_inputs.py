"""Freeze the approved cohort and verify Bruker provenance before S1 QC."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from tea_age_metadata import (RAW, REGISTER, WEB, acquisition_dirs, digest, identity_key,
                              instrument_key, parameters, parse_name, read_csv, read_register,
                              read_text, write_csv)

AUDIT = ROOT / "sample_audit"
PROVENANCE = OUT / "provenance"
MANIFESTS = {
    "D2O": ("d2o_primary_manifest.csv", "11de862ddfcdccfc0bf418cfb55c360745f982fd2e952391fad4078604c80cd7",
            "d2o_primary", "noesygppr1d", {"20221013", "20221024"}),
    "DMSO": ("dmso_comparison_manifest.csv", "bd5e963f23dda7e7ab455663378f761e78429ee4c2d193c7878b23b69f7a6558",
             "dmso_comparison", "noesy1d", {"20220904", "20220918", "20220922", "20220929"}),
}
ROLES = ("train", "validation", "test")
LABELS = ("tea_type", "age_year", "brand", "storage_location", "shipment_batch", "label_source")


def write_json(path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def verify(condition, reason):
    if not condition:
        raise ValueError(reason)


def rel(path):
    return path.relative_to(ROOT.parent).as_posix()


def file_record(path):
    return {"path": rel(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def audit_sources(master, mapping, identities):
    locations = {rel(p) for p in acquisition_dirs(RAW)}
    verify(locations == {row["acquisition_path"] for row in master}, "Acquisition directory inventory changed")
    verify(len({r["experiment_id"] for r in master}) == len(master) == len(mapping) == 275, "275 unique experiments expected")
    trace, hash_index = [], defaultdict(list)
    for row in master:
        eid = row["experiment_id"]
        folder = ROOT.parent / row["acquisition_path"]
        acq = folder / "acqus"
        pdata = folder / "pdata/1"
        raw = ROOT.parent / row["raw_path"] if row["raw_path"] else None
        spectrum = ROOT.parent / row["processed_path"] if row["processed_path"] else None
        pfile = pdata / "procs"
        title = read_text(pdata / "title")
        acquisition = parameters(acq)
        acq_id = instrument_key(read_text(acq))
        proc_id = re.search(r"/(20\d{6}/\d+)/pdata/1/procs\b", read_text(pfile).replace("\\", "/"))
        sequence = acquisition.get("PULPROG", "").strip("<>").lower()
        actual_solvent = acquisition.get("SOLVENT", "").strip("<>")
        verify(title == row["title"] and folder.name == row["original_name"], f"Title/directory changed for {eid}")
        verify(acq_id == row["instrument_experiment"] and actual_solvent == row["solvent_raw"]
               and (sequence or "UNKNOWN") == row["pulse_sequence"], f"Acquisition metadata changed for {eid}")
        verify(all(mapping[eid][k] == row[k] for k in ("sample_id", "parse_status", "label_source",
                   "replicate_id", "acquisition_path", "title", "dirname_candidate", "title_candidate", "docx_candidate")),
               f"Identity mapping differs for {eid}")
        if row["sample_id"]:
            ident = identities[row["sample_id"]]
            verify(all(str(getattr(ident, field)) == row[field] for field in LABELS), f"Register differs for {eid}")
            for label in (folder.name, title, row["docx_transcription"]):
                _, parsed = parse_name(label)
                key = identity_key(parsed)
                verify(not key or key == ident.sample_id, f"Source label differs for {eid}")
                verify(not parsed.get("rep") or parsed["rep"] == row["replicate_id"], f"Repeat evidence differs for {eid}")
        hashes = {k: digest(p) for k, p in (("acq_sha256", acq), ("raw_sha256", raw), ("spectrum_sha256", spectrum))}
        verify(all(row[k] == v for k, v in hashes.items()), f"Stored payload digest changed for {eid}")
        for k in ("raw_sha256", "spectrum_sha256"):
            if hashes[k]:
                hash_index[k, hashes[k]].append(eid)
        vi = pdata / "1i"
        trace.append(dict(
            experiment_id=eid, sample_id=row["sample_id"], **{field: row[field] for field in LABELS},
            replicate_id=row["replicate_id"], parse_status=row["parse_status"], qc_status=row["qc_status"],
            split=row["split"], dataset=row["dataset"], acquisition_path=row["acquisition_path"],
            acqus=rel(acq) if acq.is_file() else "", acqus_instrument_id=acq_id,
            procs=rel(pfile) if pfile.is_file() else "", procs_instrument_id=proc_id[1] if proc_id else "",
            procs_sha256=digest(pfile), title=title, title_sha256=digest(pdata / "title"),
            raw_path=row["raw_path"], processed_path=row["processed_path"], imaginary_path=rel(vi) if vi.is_file() else "",
            imaginary_sha256=digest(vi), direction_candidate=row["dirname_candidate"],
            title_candidate=row["title_candidate"], docx_candidate=row["docx_candidate"],
            docx_source=row["docx_source"], description=row["issues"], **hashes,
        ))
    return trace, {f"{k}/{h}": ids for (k, h), ids in hash_index.items() if len(ids) > 1}


def verify_manifests(master_by_id, trace_by_id, register):
    cohorts, hashes = {}, {}
    for solvent, (name, expected, dataset, pulse, dates) in MANIFESTS.items():
        path = AUDIT / name
        hashes[solvent] = dict(file_record(path), expected_sha256=expected)
        verify(hashes[solvent]["sha256"] == expected, f"{name}: differs from approved hash")
        items = read_csv(path)
        for row in items:
            eid, group = row["experiment_id"], row["sample_id"]
            original, lineage, label = master_by_id[eid], trace_by_id[eid], register[group]
            verify(original["dataset"] == dataset and original["sample_id"] == group, f"{eid}: cohort mismatch")
            verify(row["grade"] == label["tea_type"] and row["year"] == label["age_year"] + "Y"
                   and row["split"] == label["split"] == original["split"]
                   and row["replicate_id"] == original["replicate_id"], f"{eid}: manifest label/split mismatch")
            verify(row["solvent"] == original["solvent"] == solvent and row["pulse_sequence"] == original["pulse_sequence"] == pulse
                   and original["experiment_date"] in dates and original["valid_1h"] == "True", f"{eid}: invalid method/date")
            verify((path.parent / row["path"]).resolve() == (ROOT.parent / lineage["processed_path"]).resolve()
                   and row["sha256"] == lineage["spectrum_sha256"] and row["raw_sha256"] == lineage["raw_sha256"]
                   and bool(row["raw_sha256"]), f"{eid}: manifest payload mismatch")
            verify(lineage["acqus_instrument_id"] == eid and lineage["procs_instrument_id"] == eid, f"{eid}: Bruker lineage mismatch")
        verify(len({r["experiment_id"] for r in items}) == len(items), f"{name}: duplicate experiment")
        cohorts[solvent] = items
    verify(len(cohorts["D2O"]) == 100 and len(cohorts["DMSO"]) == 57, "Unexpected number of spectra")
    rows = cohorts["D2O"] + cohorts["DMSO"]
    intersections = {}
    for first, second in combinations(ROLES, 2):
        intersections[f"{first}/{second}"] = {}
        for key in ("sample_id", "sha256", "raw_sha256"):
            left = {r[key] for r in rows if r["split"] == first and r[key]}
            right = {r[key] for r in rows if r["split"] == second and r[key]}
            intersections[f"{first}/{second}"][key] = sorted(left & right)
            verify(not left & right, f"Data leakage for {first}/{second} by {key}")
    for key in ("experiment_id", "sha256", "raw_sha256"):
        verify(len({r[key] for r in rows}) == len(rows), f"Duplicate admitted payload by {key}")
    return cohorts, hashes, intersections


def main():
    if (OUT / "data_snapshot.json").exists():
        verify(False, "S1 input snapshot already exists")
    before = subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=ROOT, encoding="utf8").splitlines()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for name, checksum, *_ in MANIFESTS.values():
        verify(digest(AUDIT / name) == checksum, f"Approved manifest changed: {name}")
    all_register = read_csv(AUDIT / "sample_register.csv")
    register = {r["sample_id"]: r for r in all_register}
    identities = read_register()
    verify(len(identities) == len(all_register) == len(register) == 54 and set(identities) == set(register), "Register IDs differ")
    verify(all(str(getattr(identities[s], k)) == r[k] for s, r in register.items() for k in LABELS), "Register labels differ")
    master = read_csv(AUDIT / "sample_metadata_master.csv")
    by_id = {r["experiment_id"]: r for r in master}
    mapping = {r["experiment_id"]: r for r in read_csv(AUDIT / "sample_identity_mapping.csv")}
    trace, duplicates = audit_sources(master, mapping, identities)
    trace_by_id = {r["experiment_id"]: r for r in trace}
    cohorts, hashes, overlap = verify_manifests(by_id, trace_by_id, register)
    status = {r["experiment_id"] for r in master if r["parse_status"] == "identity_conflict"}
    verify(len(status) == 13 and all(not by_id[s]["sample_id"] and not by_id[s]["split"] for s in status), "Conflict quarantine changed")
    membership = {role: sorted({r["sample_id"] for r in cohorts["D2O"] if r["split"] == role}) for role in ROLES}
    past_dev = read_csv(ROOT / "result/tea_age_dual_round1/models/development_samples.csv")
    past_test = json.loads(read_text(ROOT / "result/tea_age_dual_round1/holdout/evaluation.json"))["test_hashes"]
    verify({key: len(value) for key, value in membership.items()} == dict(train=25, validation=9, test=18), "Fixed split sizes changed")
    verify(set(past_test) == set(membership["test"]), "Historical test identity differs")
    verify({r["样品编号"] for r in read_csv(WEB / "样本索引与留出答案.csv") if r["用途"] == "留出测试"} == set(past_test),
           "Historical web test identity differs")
    old_overlap = {role: len(set(membership[role]) & {r["sample_id"] for r in past_dev if r["split"] == role})
                   for role in ("train", "validation")}
    PROVENANCE.mkdir(exist_ok=True)
    for name, *_ in MANIFESTS.values():
        shutil.copyfile(AUDIT / name, PROVENANCE / name)
    order = sorted(cohorts["D2O"], key=lambda r: r["experiment_id"])
    random.SystemRandom().shuffle(order)
    anonymous = [dict(blind_id=f"Q{i:03d}", **r, proc_sha256=trace_by_id[r["experiment_id"]]["procs_sha256"],
                      acqus_sha256=trace_by_id[r["experiment_id"]]["acq_sha256"])
                 for i, r in enumerate(order, 1)]
    write_csv(PROVENANCE, "blind_id_key.csv", anonymous)
    write_csv(PROVENANCE, "source_trace.csv", trace)
    write_csv(PROVENANCE, "registered_identities.csv", all_register)
    inputs = [
        *sorted(AUDIT.glob("*")), REGISTER, RAW / "谱图样品信息.docx", *sorted((ROOT / "research_v2").glob("*.md")),
        WEB / "样本索引与留出答案.csv",
        ROOT / "result/tea_age_dual_round1/models/development_samples.csv",
        ROOT / "result/tea_age_dual_round1/holdout/evaluation.json",
        *[ROOT / f for f in ("model/tea_age/holdout_dirs.json", "model/tea_age_DMSO/holdout_dirs.json")],
    ]
    code = [*sorted(ROOT.glob("*.py")), ROOT / "tea_age_route_a.cjs", *sorted(OUT.glob("*.py"))]
    write_json(OUT / "data_snapshot.json", dict(
        experiment_id="S1_data_qc", frozen_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        code_commit=commit, git_worktree_status=before, code_files=[file_record(f) for f in code],
        input_files=[file_record(f) for f in sorted(set(inputs)) if f.is_file()], manifest_checks=hashes,
        provenance_files=[file_record(f) for f in sorted(PROVENANCE.glob("*.csv"))],
        registration_count=len(register), confirmed_identity_count=len({r["sample_id"] for r in master if r["sample_id"]}),
        acquisitions=len(master), source_parse_counts=Counter(r["parse_status"] for r in master),
        manifest_spectra={s: len(rows) for s, rows in cohorts.items()},
        manifest_identities={s: len({r["sample_id"] for r in rows}) for s, rows in cohorts.items()},
        fixed_membership=membership, intersections=overlap, legacy_round1_dev_overlap=old_overlap,
        legacy_round1_test_exact_match=True, duplicate_source_payloads=duplicates, quarantined_identity_conflicts=sorted(status),
        file_hash_scope="All canonical acqus, primary procs, fid/ser, 1r/2rr, available primary 1i and titles; identity and instrument trace in provenance/source_trace.csv",
        anonymity="Separate mapping file. Computational review receives anonymous IDs, no age, brand, grade, role, or prediction.",
    ))


if __name__ == "__main__":
    main()
