"""Audit the frozen S1 cohort and export only development curves for A/B."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
AUDIT = ROOT / "sample_audit"
S1 = OUT.parent / "S1_data_qc"
sys.path.insert(0, str(ROOT))
from tea_age_cohort import GRID, WATER, load_samples, representative, spectrum
from tea_age_metadata import digest, instrument_key, read_csv, read_text, write_csv

ROLES = ("train", "validation", "test")
EXPECTED_MANIFEST = "11de862ddfcdccfc0bf418cfb55c360745f982fd2e952391fad4078604c80cd7"


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def write_json(file, value):
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read_json(file):
    return json.loads(file.read_text(encoding="utf8"))


def hash_file(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def local_file(value):
    return (ROOT.parent / value).resolve()


def input_integrity():
    verified = read_json(S1 / "execution_verification.json")
    snapshot = read_json(S1 / "data_snapshot.json")
    evidence = verified["outputs"] + verified["figures"] + snapshot["input_files"] + snapshot["provenance_files"]
    for ref in evidence:
        file = local_file(ref["path"])
        require(digest(file) == ref["sha256"], f"S1 evidence changed: {file}")
    require(digest(AUDIT / "d2o_primary_manifest.csv") == EXPECTED_MANIFEST, "Approved D2O manifest changed")
    return snapshot, len({r["path"] for r in evidence})


def assemble(snapshot):
    approved = read_csv(AUDIT / "d2o_primary_manifest.csv")
    register = {r["sample_id"]: r for r in read_csv(AUDIT / "sample_register.csv")}
    master = {r["experiment_id"]:r for r in read_csv(AUDIT / "sample_metadata_master.csv")}
    s1_trace = {r["experiment_id"]: r for r in read_csv(S1 / "provenance/source_trace.csv")}
    decisions = {r["experiment_id"]:r for r in read_csv(S1 / "qc_decisions.csv")}
    qc = {r["blind_id"]:r for r in read_csv(S1 / "qc_spectra.csv")}
    pairs = read_csv(S1 / "qc_pairs.csv")
    pairs_by_blind = {r[side]:r for r in pairs for side in ("blind_rep1", "blind_rep2")}
    require(len(approved) == len({r["experiment_id"] for r in approved}) == len(qc) == 100, "Primary scan count changed")
    require(len(register) == 54 and len(master) == 275 and len(pairs) == 48 and len(pairs_by_blind)==96, "Unexpected S1 source counts")
    for key in ("path", "sha256", "raw_sha256"):
        require(len({r[key] for r in approved if r[key]}) == 100, f"Missing or duplicate {key}")
    members = {role:sorted({r["sample_id"] for r in approved if r["split"]==role}) for role in ROLES}
    require(members == snapshot["fixed_membership"], "Fixed identities differ from S1 snapshot")
    require({role:len(v) for role,v in members.items()} == dict(train=25,validation=9,test=18), "Identity denominators changed")
    overlap = {}
    for a,b in combinations(ROLES,2):
        overlap[f"{a}/{b}"] = {}
        for key in ("sample_id","sha256","raw_sha256"):
            va = {r[key] for r in approved if r["split"]==a}
            vb = {r[key] for r in approved if r["split"]==b}
            overlap[f"{a}/{b}"][key] = len(va & vb)
            require(not va & vb, f"Cross-split overlap: {key} {a}/{b}")
    annotated, curves_dev, pair_keys = [], {}, {}
    for r in approved:
        group, eid = r["sample_id"], r["experiment_id"]
        facts, label, source = master[eid], register[group], s1_trace[eid]
        require(label["tea_type"]==r["grade"]==facts["tea_type"] and label["age_year"]+"Y"==r["year"]==facts["age_year"]+"Y"
                and r["split"]==facts["split"]==label["split"] and group==facts["sample_id"]==source["sample_id"]
                and r["replicate_id"]==facts["replicate_id"]==source["replicate_id"]
                and facts["brand"]==label["brand"] and facts["storage_location"]==label["storage_location"]
                and r["solvent"] == "D2O" and r["pulse_sequence"] == "noesygppr1d"
                and facts["dataset"]=="d2o_primary" and facts["parse_status"]=="identified", f"Identity or cohort mismatch: {eid}")
        path = (AUDIT / r["path"]).resolve()
        raw = local_file(source["raw_path"])
        acq = local_file(source["acqus"])
        proc = local_file(source["procs"])
        require(path==local_file(source["processed_path"]) and raw.parent == path.parents[2] == acq.parent
                and proc == path.with_name("procs"), f"Source files do not belong to the same acquisition: {eid}")
        require(digest(path)==r["sha256"]==source["spectrum_sha256"]
                and digest(raw)==r["raw_sha256"]==source["raw_sha256"]
                and digest(acq)==source["acq_sha256"] and digest(proc)==source["procs_sha256"]
                and instrument_key(read_text(acq)) == eid == source["procs_instrument_id"], f"Native digest or acquisition ID: {eid}")
        flag = decisions[eid]
        blind = flag["blind_id"]
        require(flag["sample_id"]==group and flag["decision"].startswith("retained"), f"Unexpected S1 eligibility status: {eid}")
        pair = pairs_by_blind.get(blind)
        pair_keys[blind] = r
        # A checks all 100 processed spectra with a fixed, per-spectrum function.
        # Only the 65 development views can leave this process as numerical arrays.
        curve = spectrum(path)
        require(curve.shape==(8192,) and np.isfinite(curve).all() and np.max(curve)==1
                and np.all(curve[WATER]==0), f"Invalid prepared spectrum: {eid}")
        if r["split"]!="test":
            curves_dev[eid] = curve
        annotated.append(dict(r, path=os.path.relpath(path, OUT).replace("\\","/"),
                              blind_id=blind, s1_decision=flag["decision"], s1_review_reason=flag["reason"],
                              spectrum_qc_flags=qc[blind]["qc_flags"], s1_pair_id=pair["pair_id"] if pair else "",
                              s1_pair_flags=pair["pair_review_flags"] if pair else "",
                              acqus_sha256=source["acq_sha256"], procs_sha256=source["procs_sha256"]))
    abnormal = []
    for pair in pairs:
        a,b = [pair_keys[pair[f"blind_rep{i}"]] for i in (1,2)]
        require(a["sample_id"]==b["sample_id"] and a["split"]==b["split"] and
                [a["replicate_id"],b["replicate_id"]]==["1","2"] and a["raw_sha256"]!=b["raw_sha256"],
                f"Pair identity mismatch: {pair['pair_id']}")
        if pair["pair_review_flags"]:
            abnormal.append(dict(pair, sample_id=a["sample_id"], split=a["split"],
                                 experiment_rep1=a["experiment_id"], experiment_rep2=b["experiment_id"],
                                 handling="retain_both_in_representative"))
    return annotated, curves_dev, members, overlap, abnormal


def save_development(annotated, curves_dev):
    dev = [r for r in annotated if r["split"] != "test"]
    write_csv(OUT, "development_manifest.csv", dev)
    samples = load_samples(OUT / "development_manifest.csv")
    view_by_path = {(OUT / r["path"]).resolve():r["experiment_id"] for r in dev}
    views = {s.sample_id:[curves_dev[view_by_path[f]] for f in s.scans] for s in samples}
    reps = {s.sample_id:representative(views[s.sample_id]) for s in samples}
    require(len(curves_dev)==65 and len(samples)==len(reps)==34, "Development cache denominators differ")
    for key,items in views.items():
        expected = np.mean(items,axis=0)
        require(np.array_equal(reps[key],expected/expected.max()), f"Invalid equal-weight aggregation {key}")
        if len(items)==1:
            require(np.array_equal(reps[key],items[0]), f"Single view unexpectedly changed for {key}")
    np.savez_compressed(OUT / "development_curves.npz", ppm=GRID[:-1], sample_ids=np.array(list(reps)),
                        representatives=np.stack(list(reps.values())), experiment_ids=np.array(list(curves_dev)),
                        views=np.stack(list(curves_dev.values())))


def main():
    require(not (OUT/"data_version.json").exists(), "A/B dataset already frozen")
    snapshot, proof_count = input_integrity()
    annotated, curves, members, overlap, abnormal = assemble(snapshot)
    write_csv(OUT, "dataset_manifest.csv", annotated)
    write_csv(OUT, "flagged_parallel_pairs.csv", abnormal)
    save_development(annotated, curves)
    manifest_sha = hash_file(OUT / "dataset_manifest.csv")
    dev_sha = hash_file(OUT / "development_manifest.csv")
    (OUT/"MANIFEST_SHA256.txt").write_text(f"{manifest_sha}  dataset_manifest.csv\n{dev_sha}  development_manifest.csv\n", encoding="ascii")
    scan_counts = Counter(r["split"] for r in annotated)
    group_sizes = Counter(Counter(r["sample_id"] for r in annotated).values())
    flags = Counter(x for r in annotated for x in r["spectrum_qc_flags"].split(";") if x)
    reviewed = sum(r["s1_decision"]=="retained_pending_targeted_review" for r in annotated)
    heading = "| 茶类 / 年份 | 训练实物 | 验证实物 | 历史留出实物 |\n| --- | ---: | ---: | ---: |"
    id_labels = {r["sample_id"]:(r["grade"],r["year"],r["split"]) for r in annotated}
    cells = Counter(id_labels.values())
    distribution = [f"| {g} / {y} | {' | '.join(str(cells[g,y,r]) for r in ROLES)} |"
                    for g in ("YZ","MD","SM") for y in ("1Y","3Y","7Y")]
    parts = [
        "# A 阶段数据质量与冻结摘要",
        "沿用 2022-10-13 和 2022-10-24 的 D₂O noesygppr1d。核验 100 条主谱和 52 个相互独立的登记实物，"
        "逐谱检查原机实验号、样品标签、原始 FID、acqus、procs、1r 及关键哈希。100/100 谱均可按项目共享预处理产生"
        "有限且有效的 8192 点向量。DMSO 仍为独立数据。",
        "| 子集 | 实物 | 谱 | 本轮角色 |\n| --- | ---: | ---: | --- |\n"
        + "\n".join(f"| {role} | {len(members[role])} | {scan_counts[role]} | {why} |"
                    for role,why in zip(ROLES,("拟合","验证","只做身份、哈希、文件质量核验"))) ,
        heading + "\n" + "\n".join(distribution),
        "三对集合之间，实物身份、原始采集及处理谱 SHA-256 的交集均为零。"
        f"{group_sizes[2]} 个实物各有两条明确平行谱，{group_sizes[1]} 个实物只有一条谱；"
        "每条先按既有流程独立预处理，平行谱等权平均后再按峰值归一为一条代表谱。"
        "B 阶段文件只含 34 个开发实物、65 条技术谱，历史 18 个身份不进入模型缓存。",
        f"保留全部 100 条入组谱，包括 {sum(bool(r['spectrum_qc_flags']) for r in annotated)} 条有逐谱警报的谱、"
        f"{len(abnormal)} 对有平行警报的实物以及合并标记后 {reviewed} 条优先复核谱。"
        "同一谱的警报可叠加。13 条已有年份冲突继续留在 S1 隔离记录。P36/P38 等平行谱仍按既定规则等权聚合。",
        "逐谱警报计数为 " + "、".join(f"{key} {n}" for key,n in flags.most_common()) + "。",
        f"当前数据清单 SHA-256 为 \u0060{manifest_sha}\u0060。开发清单 SHA-256 为 \u0060{dev_sha}\u0060。"
        "两份清单均含样品 ID、实验编号、原始及处理谱哈希、S1 状态和平行警报。",
        "[当前清单](dataset_manifest.csv) · [开发清单](development_manifest.csv) · [平行警报](flagged_parallel_pairs.csv) · [冻结凭证](data_version.json) · [S1 报告](../S1_data_qc/S1_REPORT.md)",
    ]
    (OUT/"DATASET_SUMMARY.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")
    write_json(OUT/"data_version.json", dict(
        run="A_B_baseline", timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        original_manifest_sha256=EXPECTED_MANIFEST, dataset_manifest_sha256=manifest_sha,
        development_manifest_sha256=dev_sha, development_cache_sha256=hash_file(OUT/"development_curves.npz"),
        s1_snapshot_sha256=hash_file(S1/"data_snapshot.json"), checked_s1_artifacts=proof_count,
        fixed_membership=members, spectra_per_split=scan_counts, intersections=overlap,
        worktree_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip(),
        code_hashes={p.relative_to(ROOT).as_posix():digest(p) for p in
                     (Path(__file__).resolve(),ROOT/"tea_age_cohort.py",ROOT/"tea_age_metadata.py",
                      ROOT/"DeepMID_TeaAge.py",ROOT/"tea_age_dual.py",ROOT/"grouped_tea_age.py",ROOT/"run_augmented_grouped.py")},
        aggregation="equal mean of individually preprocessed views, then maximum normalization",
        cohort_for_models=["train","validation"], historical_array_exported=False,
    ))
    print("A complete: 100 spectra checked; 25 train/9 validation/18 sealed; development cache exported.", flush=True)


if __name__ == "__main__":
    main()
