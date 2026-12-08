"""Rebuild the TeaAge metadata inventory and sample-level manifests without training."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import percentile_filter

from tea_age_metadata import (
    DMSO_DATES, EARLY_DATES, METHOD_TITLE, PRIMARY_DATES, PROCESSED_COMPONENTS, RAW, ROOT, WEB, YEARS,
    acquisition_dirs, digest, document_label, experiment_kind, identity_key, instrument_key, joined,
    native_files, parameters, parse_name, read_1r, read_register, read_text, relative, solvent_code,
)
from tea_age_audit_reports import write_reports
from tea_age_split_audit import historical_memberships, split_summary

OUT = ROOT / "sample_audit"
FLAT = re.compile(r"^(YZ|MD|SM)_([A-Z]{2})_([137]Y)_(FD|FZ)(?:_(D2O|DMSO)_.*?_rep(\d+).*)?$", re.I)
VIEWS = {
    "D2O_FLAT": ROOT / "data_processed/D2O_FLAT",
    "DMSO_FLAT": ROOT / "data_processed/DMSO_FLAT",
    "white_tea_library": ROOT / "white_tea_library",
    "native_web_holdout": WEB / "Bruker原生测试",
    "flavor_reference": ROOT / "data",
    "flavor_backup": ROOT.parent / "DeepMID_Backup_Flavor_V1/data",
}


def raw_files(folder):
    return next((p for p in (folder / "fid", folder / "ser") if p.is_file() and p.stat().st_size), None)


def primary_processed(folder):
    return next((p for p in (folder / "pdata/1/1r", folder / "pdata/1/2rr") if p.is_file()), None)


def assess_1h(file, solvent):
    ppm, intensity = read_1r(file)
    if ppm[0] > 0.5 or ppm[-1] < 9.5:
        raise ValueError("ppm axis does not cover 0.5–9.5")
    grid = np.linspace(0.5, 9.5, 8193)
    signal = np.interp(grid, ppm, intensity)
    signal = signal - percentile_filter(signal, percentile=10, size=129)
    masks = ((4.5, 5.1),) if solvent == "D2O" else ((2.35, 2.65), (3.15, 3.55))
    for left, right in masks:
        signal[(grid >= left) & (grid <= right)] = 0
    if signal[:-1].max() <= 0:
        raise ValueError("no positive signal after baseline and solvent mask")


def inspect(folder, register):
    date = folder.parent.name[:8]
    number = int(re.match(r"\d+", folder.name)[0])
    acq = parameters(folder / "acqus")
    pulse = acq.get("PULPROG", "").strip("<>").lower()
    raw_medium = acq.get("SOLVENT", "").strip("<>")
    nucleus = acq.get("NUC1", "").strip("<>")
    acq_key = instrument_key(read_text(folder / "acqus"))
    experiment_id = f"{date}/{number}"
    titles = sorted({read_text(p) for p in (folder / "pdata").glob("*/title")} - {""})
    title = read_text(folder / "pdata/1/title")
    doc_ref, doc_name = document_label(date, number)
    names = {"directory": folder.name, "title": title, "docx": doc_name}
    names.update({f"other_title_{i}": name for i, name in enumerate(titles) if name != title})
    evidence = {source: parse_name(name) for source, name in names.items()}
    candidates = {field: {values[field] for _, values in evidence.values() if field in values}
                  for field in ("tea", "brand", "age", "site", "rep", "solvent")}
    disputed = {field for field in ("tea", "brand", "age", "site", "rep") if len(candidates[field]) > 1}
    resolved = {field: next(iter(values)) for field, values in candidates.items() if len(values) == 1}
    key = identity_key(resolved)
    identity = register.get(key) if not disputed and date not in EARLY_DATES else None
    if not identity and date not in EARLY_DATES:
        # A replicate conflict leaves the physical identity known, but blocks admission.
        if disputed == {"rep"}:
            identity = register.get(key)
    medium = solvent_code(raw_medium)
    explicit = set(candidates["solvent"])
    if date in EARLY_DATES:
        explicit.update(m for name in titles if (m := solvent_code(name)))
    possible_media = explicit | ({medium} if medium else set())
    medium_conflict = len(possible_media) > 1
    solvent = next(iter(possible_media)) if len(possible_media) == 1 else "UNKNOWN"
    if not possible_media and not raw_medium and pulse == "noesygppr1d":
        solvent = "D2O"
    solvent_basis = joined(
        ([f"acqus:SOLVENT={raw_medium}"] if raw_medium else [])
        + [f"label:{code}" for code in explicit]
        + (["Excel Sheet1!E33: noesygppr1d"] if solvent == "D2O" and not possible_media else [])
    )
    title_tail = title.upper().split()[-1] if title else ""
    sequence_note = ""
    if title_tail in METHOD_TITLE and METHOD_TITLE[title_tail] != pulse:
        sequence_note = f"title:{title_tail.lower()} / acqus:{pulse}"
    raw = raw_files(folder)
    spectrum = primary_processed(folder)
    kind = experiment_kind(pulse, nucleus)
    quality = "raw_only" if raw else "no_signal_file"
    qc_detail = ""
    if spectrum:
        try:
            if spectrum.name == "1r":
                if not spectrum.with_name("procs").is_file():
                    raise ValueError("missing matching pdata/1/procs")
                if kind.startswith("1h_") and solvent in {"D2O", "DMSO"}:
                    assess_1h(spectrum, solvent)
                else:
                    read_1r(spectrum)
            elif not (spectrum.with_name("proc2s").is_file() and spectrum.with_name("procs").is_file()
                      and spectrum.stat().st_size > 0):
                raise ValueError("missing 2D payload or processing parameters")
            quality = "processed_with_raw" if raw else "processed_only"
        except (KeyError, ValueError, OSError, ZeroDivisionError) as exc:
            quality, qc_detail = "invalid_processed", str(exc)
    if date in EARLY_DATES:
        status, confidence = "excluded_noncohort", "NOT_APPLICABLE"
    elif disputed:
        status, confidence = "identity_conflict", "LOW"
    elif medium_conflict and identity:
        status, confidence = "solvent_conflict", "HIGH"
    elif not identity:
        status, confidence = "unresolved_identity", "LOW"
    elif sum(bool(fields) for _, fields in evidence.values()) >= 2:
        status, confidence = "identified", "HIGH"
    else:
        status, confidence = "identified", "MEDIUM"
    notes = ([f"identity_conflict:{field}" for field in sorted(disputed)]
             + (["solvent_conflict"] if medium_conflict else [])
             + (["pulse_title_conflict"] if sequence_note else [])
             + (["instrument_experiment_id_differs"] if acq_key and acq_key != experiment_id else []))
    return dict(
        experiment_id=experiment_id, sample_id=identity.sample_id if identity else "",
        tea_type=identity.tea_type if identity else resolved.get("tea", ""),
        age_year=identity.age_year if identity else resolved.get("age", ""),
        storage_location=identity.storage_location if identity else resolved.get("site", ""),
        brand=identity.brand if identity else resolved.get("brand", ""),
        shipment_batch=identity.shipment_batch if identity else "",
        solvent=solvent, pulse_sequence=pulse or "UNKNOWN", replicate_id=resolved.get("rep", ""),
        experiment_date=date, spectrum_path=relative(spectrum or raw) if (spectrum or raw) else "",
        experiment_type=kind, label_source=identity.label_source if identity else "",
        parse_status=status, confidence=confidence, experiment_number=number,
        role=EARLY_DATES.get(date, "method_comparison" if date == "20230410" or number >= 366 else "candidate"),
        original_name=folder.name, acquisition_path=relative(folder), title=title, other_titles=joined(t for t in titles if t != title),
        dirname_candidate=identity_key(evidence["directory"][1]), title_candidate=identity_key(evidence["title"][1]),
        docx_candidate=identity_key(evidence["docx"][1]), docx_source=doc_ref, docx_transcription=doc_name,
        parse_evidence=json.dumps({src: dict(rule=rule, **fields) for src, (rule, fields) in evidence.items() if rule}, ensure_ascii=False),
        register_name=identity.register_name if identity else "", instrument_experiment=acq_key,
        solvent_raw=raw_medium, solvent_evidence=solvent_basis, nucleus=nucleus,
        pulse_evidence=f"acqus:PULPROG={pulse}" if pulse else "", pulse_title_note=sequence_note,
        qc_status=quality, qc_detail=qc_detail, raw_path=relative(raw) if raw else "",
        processed_path=relative(spectrum) if spectrum else "",
        processing_parameters_path=relative(spectrum.with_name("procs")) if spectrum and spectrum.with_name("procs").is_file() else "",
        acq_sha256=digest(folder / "acqus"),
        raw_sha256=digest(raw), spectrum_sha256=digest(spectrum), issues=joined(notes),
    )


def nominal_group(name):
    match = FLAT.fullmatch(name)
    return "_".join(match.groups()[:4]).upper() if match else ""


def view_label(folder, view):
    if view.endswith("_FLAT"):
        return nominal_group(folder.name)
    if view == "white_tea_library":
        parts = folder.relative_to(VIEWS[view]).parts
        if len(parts) >= 3 and re.fullmatch(r"(FD|FZ)_(GF|DY|TH)_[12]", parts[2]):
            site, brand, _ = parts[2].split("_")
            return nominal_group(f"{parts[0]}_{brand}_{parts[1]}_{site}")
    return ""


def inventory(master):
    index = defaultdict(list)
    for row in master:
        for key in ("raw_sha256", "spectrum_sha256", "acq_sha256"):
            if row[key]:
                index[key, row[key]].append(row)
    files, aliases = [], {}
    original_by_id = {r["experiment_id"]: r for r in master}
    for folder, view, original in (
        [(ROOT.parent / r["acquisition_path"], "original", r) for r in master]
        + [(folder, view, None) for view, root in VIEWS.items() for folder in acquisition_dirs(root)]
    ):
        raw, spectrum = raw_files(folder), primary_processed(folder)
        paths = {raw: "raw_sha256", spectrum: "spectrum_sha256", folder / "acqus": "acq_sha256"}
        hashes = {key: original[key] if original else digest(p)
                  for key, p in (("raw_sha256", raw), ("spectrum_sha256", spectrum), ("acq_sha256", folder / "acqus"))}
        instrument = instrument_key(read_text(folder / "acqus"))
        matches = defaultdict(set)
        for key, value in hashes.items():
            for row in index[key, value]:
                matches[row["experiment_id"]].add(key)
        if original:
            matched, basis = original, "original"
        else:
            ranked = sorted(matches, key=lambda id_: (id_ == instrument, len(matches[id_])), reverse=True)
            tied = len(ranked) > 1 and (
                (ranked[0] == instrument, len(matches[ranked[0]])) == (ranked[1] == instrument, len(matches[ranked[1]]))
            )
            matched = None if not ranked or tied else original_by_id[ranked[0]]
            basis = joined(matches[ranked[0]]) if matched else ""
        group = view_label(folder, view)
        resolved = matched["sample_id"] if matched else ""
        status = ("unrelated_flavor" if view.startswith("flavor") else "linked" if matched
                  else "ambiguous_lineage" if matches else "unlinked")
        entry = dict(
            collection=view, directory=relative(folder), original_name=folder.name, experiment_id=matched["experiment_id"] if matched else "",
            sample_id=resolved, nominal_sample_id=group, instrument_experiment=instrument, lineage_status=status,
            lineage_basis=basis, lineage_candidates=joined(matches), nominal_label_conflict=bool(resolved and group and group != resolved),
            source_parse_status=matched["parse_status"] if matched else "", **hashes,
        )
        aliases[entry["directory"]] = entry
        for p in native_files(folder):
            checksum = hashes[paths[p]] if p in paths else digest(p) if p.name in PROCESSED_COMPONENTS else ""
            files.append(dict(entry, path=relative(p), filename=p.name, byte_size=p.stat().st_size, sha256=checksum))
    return files, aliases


def assign_admission(master):
    used = {}
    for row in master:
        row.update(valid_1h=False, dataset="excluded", duplicate_of="", split="")
        if row["parse_status"] != "identified" or row["qc_status"] not in {"processed_with_raw", "processed_only"}:
            continue
        row["valid_1h"] = (row["experiment_type"].startswith("1h_") and row["nucleus"] == "1H"
                           and row["solvent"] in {"D2O", "DMSO"})
        if not row["valid_1h"]:
            row["dataset"] = "method_only"
            continue
        checksum = row["spectrum_sha256"]
        if checksum in used:
            row["duplicate_of"] = used[checksum]["experiment_id"]
        else:
            used[checksum] = row
        if row["experiment_date"] in PRIMARY_DATES and row["solvent"] == "D2O" and row["pulse_sequence"] == "noesygppr1d":
            row["dataset"] = "d2o_primary"
        elif row["experiment_date"] in DMSO_DATES and row["solvent"] == "DMSO" and row["pulse_sequence"] == "noesy1d":
            row["dataset"] = "dmso_comparison"
        else:
            row["dataset"] = "method_only"
    all_hashes = {}
    for field in ("raw_sha256", "spectrum_sha256"):
        groups = defaultdict(list)
        all_hashes[field] = groups
        for row in master:
            if row[field]:
                groups[row[field]].append(row)
        for rows in groups.values():
            if len(rows) < 2:
                continue
            known = {r["sample_id"] for r in rows if r["sample_id"]}
            if len(known) > 1:
                for row in rows:
                    row["valid_1h"], row["dataset"], row["parse_status"] = False, "excluded", "duplicate_label_conflict"
                    row["issues"] = joined([row["issues"], f"same_{field}_different_identity"])
                continue
            admitted = {}
            for row in rows:
                dataset = row["dataset"]
                if dataset in admitted:
                    row["duplicate_of"] = admitted[dataset]
                    row["dataset"] = "duplicate_excluded"
                elif dataset in {"d2o_primary", "dmso_comparison"}:
                    admitted[dataset] = row["experiment_id"]
    return all_hashes["spectrum_sha256"]


def select_cohort(master, register, previous_tests):
    available = {r["sample_id"] for r in master if r["dataset"] == "d2o_primary"}
    assignment = {}
    for tea in ("YZ", "MD", "SM"):
        for age in YEARS:
            group = sorted((i.sample_id for i in register.values() if i.tea_type == tea and i.age_year == age))
            primary = [i for i in group if i in available]
            if len(primary) < 4:
                raise ValueError(f"Too few primary physical samples for {tea}/{age}")
            # Keep historical test identities reserved even if their current scan is unavailable.
            test = [i for i in group if i in previous_tests]
            remaining = [i for i in primary if i not in test]
            remaining.sort(key=lambda sample: hashlib.sha256(f"42/{sample}".encode()).digest())
            deficit = max(0, 2 - sum(i in available for i in test))
            test.extend(remaining[:deficit])
            validation = remaining[deficit]
            assignment.update({i: "test" if i in test else "validation" if i == validation else "train" for i in group})
    for row in master:
        row["split"] = assignment.get(row["sample_id"], "") if row["dataset"] in {"d2o_primary", "dmso_comparison"} else ""
    return assignment


def inventory_exports(files, historical):
    for row in historical:
        if row["study"] != "website_64":
            continue
        path = ROOT.parent / row["historical_entry"]
        stat = path.stat()
        files.append(dict(collection="web_csv_export", directory=relative(path.parent), original_name=path.name,
                          experiment_id=row["experiment_id"], sample_id=row["sample_id"],
                          nominal_sample_id=row["nominal_sample_id"], lineage_status="linked_representative",
                          lineage_basis="website_index (representative may aggregate replicates)",
                          source_parse_status=row["status"], path=row["historical_entry"], filename=path.name,
                          byte_size=stat.st_size, sha256=row["export_sha256"]))
    for path in sorted(RAW.rglob("*.mnova")):
        with path.open("rb") as handle:
            header = handle.read(24).decode("ascii", errors="replace")
        files.append(dict(collection="mnova_project", directory=relative(path.parent), original_name=path.name,
                          lineage_status="proprietary_project_contents_unverified", path=relative(path),
                          lineage_basis=header, filename=path.name, byte_size=path.stat().st_size, sha256=digest(path)))
    verify = ROOT.parent / "render_tmp/tea_age_web_verify"
    expected = verify / "expected.json"
    mapped = {item["grade"]: item["sample"] for item in json.loads(read_text(expected))} if expected.is_file() else {}
    for path in sorted(verify.glob("*.csv")):
        group = mapped.get(path.stem, "")
        files.append(dict(collection="web_verification_csv", directory=relative(path.parent), original_name=path.name,
                          sample_id=group, lineage_status="verification_export", path=relative(path),
                          lineage_basis=relative(expected) if group else "", filename=path.name,
                          byte_size=path.stat().st_size, sha256=digest(path)))


def input_archive_coverage():
    archive = ROOT / "白茶FID-大创.zip"
    with zipfile.ZipFile(archive) as z:
        archived = {m.filename: m.file_size for m in z.infolist() if not m.is_dir()}
    local = {p.relative_to(ROOT).as_posix(): p.stat().st_size for p in RAW.rglob("*") if p.is_file()}
    return sorted(set(archived) - set(local)), sorted(set(local) - set(archived)), sorted(
        p for p in archived.keys() & local.keys() if archived[p] != local[p]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    if out == ROOT or out in RAW.parents or out.is_relative_to(RAW):
        parser.error("Use a separate audit output directory")
    out.mkdir(parents=True, exist_ok=True)
    register = read_register()
    master = [inspect(folder, register) for folder in acquisition_dirs(RAW)]
    master.sort(key=lambda r: (r["experiment_date"], r["experiment_number"]))
    by_hash = assign_admission(master)
    files, aliases = inventory(master)
    history, previous_tests = historical_memberships(master, aliases, nominal_group)
    assignment = select_cohort(master, register, previous_tests)
    inventory_exports(files, history)
    summary, leakage = split_summary(history)
    archive_coverage = input_archive_coverage()
    write_reports(out, register, master, files, aliases, assignment, history, summary, leakage, by_hash, archive_coverage)


if __name__ == "__main__":
    main()
