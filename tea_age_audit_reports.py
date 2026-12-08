"""Write the TeaAge audit tables, manifests, and Markdown reports."""

import os
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations, product

from tea_age_metadata import ROOT, YEARS, joined, write_csv


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in values) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)])


def n_ids(rows):
    return len({r["sample_id"] for r in rows if r["sample_id"]})


def manifest(out, master, dataset):
    rows = [
        dict(sample_id=r["sample_id"], grade=r["tea_type"], year=f'{r["age_year"]}Y', split=r["split"],
             path=os.path.relpath(ROOT.parent / r["processed_path"], out).replace("\\", "/"),
             experiment_id=r["experiment_id"], replicate_id=r["replicate_id"], solvent=r["solvent"],
             pulse_sequence=r["pulse_sequence"], sha256=r["spectrum_sha256"], raw_sha256=r["raw_sha256"])
        for r in master if r["dataset"] == dataset
    ]
    write_csv(out, f"{dataset}_manifest.csv", rows)
    return rows


def distribution(register, master):
    rows = []
    for tea, age in product(("YZ", "MD", "SM"), YEARS):
        count = sum((i.tea_type, i.age_year) == (tea, age) for i in register.values())
        observed = [r for r in master if (r["tea_type"], r["age_year"]) == (tea, age) and r["sample_id"]]
        primary = [r for r in observed if r["dataset"] == "d2o_primary"]
        dmso = [r for r in observed if r["dataset"] == "dmso_comparison"]
        rows.append(dict(
            tea_type=tea, age_year=age, register_identities=count, expected_register_replicates=2 * count,
            identified_identities=n_ids(observed), d2o_primary_identities=n_ids(primary), d2o_primary_spectra=len(primary),
            dmso_comparison_identities=n_ids(dmso), dmso_comparison_spectra=len(dmso),
            primary_train_ids=n_ids(r for r in primary if r["split"] == "train"),
            primary_validation_ids=n_ids(r for r in primary if r["split"] == "validation"),
            primary_test_ids=n_ids(r for r in primary if r["split"] == "test"),
        ))
    return rows


def aggregate(master, register):
    results = []
    for field in ("tea_type", "age_year", "brand", "shipment_batch", "storage_location", "solvent",
                  "solvent_raw", "pulse_sequence", "experiment_type", "experiment_date", "qc_status",
                  "parse_status", "dataset"):
        reg_values = Counter(getattr(i, field) for i in register.values() if hasattr(i, field))
        values = {r[field] for r in master} | reg_values.keys()
        for value in sorted(values, key=str):
            matched = [r for r in master if r[field] == value]
            results.append(dict(
                dimension=field, category=value if value != "" else "UNKNOWN", original_rows=len(matched),
                matched_identities=n_ids(matched), register_identities=reg_values[value] if reg_values else "",
                valid_1h=sum(r["valid_1h"] and not r["duplicate_of"] for r in matched),
                d2o_primary=sum(r["dataset"] == "d2o_primary" for r in matched),
                dmso_comparison=sum(r["dataset"] == "dmso_comparison" for r in matched),
            ))
    return results


def write_reports(out, register, master, files, aliases, assignment, history, summary, leakage, by_hash, archive):
    write_csv(out, "sample_metadata_master.csv", master)
    mapping_fields = ("experiment_id", "original_name", "acquisition_path", "title", "sample_id", "tea_type", "age_year",
                      "brand", "storage_location", "shipment_batch", "replicate_id", "label_source", "register_name",
                      "dirname_candidate", "title_candidate", "docx_candidate", "docx_source", "docx_transcription",
                      "parse_status", "confidence", "parse_evidence", "dataset", "split", "issues")
    write_csv(out, "sample_identity_mapping.csv", master, mapping_fields)
    write_csv(out, "spectrum_file_inventory.csv", files, list(dict.fromkeys(k for r in files for k in r)))
    write_csv(out, "spectrum_directory_lineage.csv", list(aliases.values()))
    unresolved = [r for r in master if r["parse_status"] not in {"identified", "excluded_noncohort"}
                  or (r["parse_status"] == "identified" and (
                      r["qc_status"] not in {"processed_with_raw", "processed_only"} or r["issues"]
                      or not r["replicate_id"] or r["solvent"] == "UNKNOWN" or r["pulse_sequence"] == "UNKNOWN"))]
    write_csv(out, "unresolved_samples.csv", unresolved, list(master[0]))
    dims = aggregate(master, register)
    write_csv(out, "sample_audit_counts.csv", dims)
    dist = distribution(register, master)
    write_csv(out, "sample_distribution_report.csv", dist)
    by_group = defaultdict(list)
    repeats = defaultdict(list)
    for row in master:
        by_group[row["sample_id"]].append(row)
        if row["sample_id"] and row["replicate_id"] and (row["raw_sha256"] or row["spectrum_sha256"]):
            repeats[row["sample_id"], row["solvent"], row["pulse_sequence"], row["replicate_id"]].append(row)
    register_rows = []
    for group, ident in sorted(register.items()):
        experiments = by_group[group]
        primary = [r for r in experiments if r["dataset"] == "d2o_primary"]
        dmso = [r for r in experiments if r["dataset"] == "dmso_comparison"]
        register_rows.append(dict(asdict(ident), expected_replicates=2, split=assignment[group],
                                  observed_experiments=len(experiments), d2o_primary_spectra=len(primary),
                                  d2o_replicate_ids=joined(r["replicate_id"] for r in primary),
                                  dmso_comparison_spectra=len(dmso), dmso_replicate_ids=joined(r["replicate_id"] for r in dmso)))
    write_csv(out, "sample_register.csv", register_rows)
    primary = manifest(out, master, "d2o_primary")
    dmso = manifest(out, master, "dmso_comparison")
    write_csv(out, "historical_split_membership.csv", history, list(dict.fromkeys(k for r in history for k in r)))
    write_csv(out, "historical_split_summary.csv", summary)
    write_csv(out, "historical_leakage_details.csv", leakage, [
        "study", "fold", "check", "matched_value", "roles", "split", "sample_id", "replicate_id", "experiment_id", "historical_entry"
    ])
    write_csv(out, "repeated_measurements.csv", [
        dict(sample_id=key[0], solvent=key[1], pulse_sequence=key[2], replicate_id=key[3], count=len(rows),
             experiment_ids=joined(r["experiment_id"] for r in rows), datasets=joined(r["dataset"] for r in rows),
             distinct_payloads=len({r["spectrum_sha256"] or r["raw_sha256"] for r in rows}))
        for key, rows in repeats.items() if len(rows) > 1
    ], ["sample_id", "solvent", "pulse_sequence", "replicate_id", "count", "experiment_ids", "datasets", "distinct_payloads"])
    write_audit_report(out, master, register, files, aliases, dist, dims, primary, dmso, unresolved, by_hash, archive)
    write_leakage_report(out, primary, dmso, summary, history)


def write_audit_report(out, master, register, files, aliases, dist, dims, primary, dmso, unresolved, by_hash, archive):
    eligible = [r for r in master if r["valid_1h"] and not r["duplicate_of"]]
    valid = Counter(r["solvent"] for r in eligible)
    raw = Counter(r["solvent"] for r in eligible if r["raw_sha256"])
    conflicts = [r for r in master if r["parse_status"] == "identity_conflict"]
    age_conflicts = [r for r in conflicts if "identity_conflict:age" in r["issues"]]
    early = [r for r in master if r["parse_status"] == "excluded_noncohort"]
    no_identity = [r for r in master if r["parse_status"] != "excluded_noncohort" and not r["sample_id"]]
    p_ids, d_ids = ({r["sample_id"] for r in rows} for rows in (primary, dmso))
    missing_raw = [r["experiment_id"] for r in eligible if not r["raw_sha256"]]
    lineage = Counter((r["collection"], r["lineage_status"]) for r in aliases.values())
    unreadable = [r for r in master if r["qc_status"] not in {"processed_with_raw", "processed_only"}]
    raw_duplicates = Counter(r["raw_sha256"] for r in master if r["raw_sha256"])
    parts = [
        "# 白茶 NMR 样品审计",
        f"原始白茶目录有 **{len(master)} 个实验记录**。送样表登记 **{len(register)} 个实物身份**，"
        f"原始实验中可匹配 **{n_ids(master)} 个**。送样表记载的 108 个平行位次是登记口径。"
        f"确认身份并通过一维氢谱文件检查的谱图有 **D2O {valid['D2O']} 条**、"
        f"**DMSO {valid['DMSO']} 条**，其中同时保存原始采集文件的分别为 {raw['D2O']}、{raw['DMSO']} 条。",
        f"主 D2O 一维 NOESY 有 **{len(primary)} 条 / {len(p_ids)} 个身份**。同序列 DMSO 对照有 "
        f"**{len(dmso)} 条 / {len(d_ids)} 个身份**。两队列共有 {len(p_ids & d_ids)} 个身份可做配对研究。",
        f"候选或方法日期中，**{len(no_identity)} 条**无法确定实物身份，"
        f"其中 **{len(conflicts)} 条**有身份来源冲突，**{len(age_conflicts)} 条**涉及年份。"
        f"早期参考及提取实验共 {len(early)} 条，均保留在总表。"
        f"复核清单共 {len(unresolved)} 条，还包括已确认身份但缺平行号、存在方法标注差异或缺有效处理谱的记录。",
        "## 茶类与年份分布",
        table(("茶类", "年份", "登记身份", "原始数据确认身份", "D2O 主研究身份", "D2O 谱", "DMSO 对照身份", "DMSO 谱"),
              [tuple(r[k] for k in ("tea_type", "age_year", "register_identities", "identified_identities",
                                   "d2o_primary_identities", "d2o_primary_spectra", "dmso_comparison_identities",
                                   "dmso_comparison_spectra")) for r in dist]),
        "主研究缺失的登记身份为 " + ("、".join(sorted(set(register) - p_ids)) or "无") + "。",
        "2022-10-13 的主研究候选为福州库、水与含 D2O 盐体系。2022-10-24 为福鼎库、含 D2O 盐体系。"
        "日期、库位和介质配方在这两批共变，不能在组间直接分离它们的效应。",
        "## 冲突与缺失",
        table(("实验", "原目录候选", "本地标题候选", "Word 截图候选", "冲突字段"),
              [(r["experiment_id"], r["dirname_candidate"], r["title_candidate"], r["docx_candidate"], r["issues"]) for r in conflicts]),
        "2022-09-22 的 Word 截图与本地标题支持同一顺序，和部分磁盘中文目录名不一致。"
        "2022-10-24 的 26、30 号同样存在两套来源。送样表证明相应登记身份存在，实物对应仍需原装管或原始记录确认。"
        "2022-10-24 的 11 号由 Word 截图定位登记身份，只保留原始采集文件。",
        "Sheet2 的 N5 和 N6 都写福州库天湖白毫银针 3 年。Sheet1 的 B30–B32 编号清单和实验标题都支持 1、3、7 年各一个。"
        "Sheet1 的 E23 所写「每组 12 个生物学重复」与编号清单及 E24 冲突，每组登记 6 个独立身份、12 个平行位次。",
        f"主目录内有 {len(unreadable)} 个实验缺可用处理谱或文件检查未通过。有效一维谱中仅存处理谱的实验为 "
        f"{joined(missing_raw) or '无'}。有效表示通过文件级检查，尚未逐谱完成相位、基线、参考峰及信噪比的人工复核。",
        f"原始实验之间发现 {sum(len(g) > 1 for g in by_hash.values())} 组相同处理信号哈希、"
        f"{sum(n > 1 for n in raw_duplicates.values())} 组相同 FID/ser 哈希。别名副本的证据在目录谱系表，"
        "同一实物、溶剂、序列和平行号的重复采集在 repeated_measurements.csv。",
        "## 文件覆盖",
        f"谱文件索引共 {len(files)} 行，包括原始采集、处理谱、处理参数、标题和网站导出。"
        f"压缩包与解压目录比较文件名和字节数，压缩包独有 {len(archive[0])} 个，解压目录独有 {len(archive[1])} 个，"
        f"同名异长 {len(archive[2])} 个。差异路径为 {joined(archive[0] + archive[1] + archive[2]) or '无'}。",
        f"目录内有 {sum(r['collection'] == 'mnova_project' for r in files)} 个 MestReNova 专有工程。"
        "已核对文件头、路径、大小和哈希，当前环境没有可读其内部谱图索引的软件。统计基于可独立读取的 Bruker 采集和处理文件。",
        table(("来源", "谱系状态", "实验目录数"), [(name, state, count) for (name, state), count in sorted(lineage.items())]),
        "## 元数据分布",
    ]
    for field in ("tea_type", "age_year", "brand", "shipment_batch", "storage_location", "experiment_date",
                  "solvent", "solvent_raw", "pulse_sequence", "experiment_type", "qc_status"):
        parts.extend([f"### {field}", table(
            ("取值", "原始记录", "已匹配实物", "登记实物", "有效一维氢谱", "D2O 主研究", "DMSO 对照"),
            [list(r.values())[1:] for r in dims if r["dimension"] == field]
        )])
    (out / "sample_audit_report.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def write_leakage_report(out, primary, dmso, summary, history):
    rows = primary + dmso
    for field in ("sample_id", "sha256", "raw_sha256"):
        groups = [{r[field] for r in rows if r["split"] == split and r[field]} for split in ("train", "validation", "test")]
        assert not any(left & right for left, right in combinations(groups, 2)), field
    web = [r for r in history if r["study"] == "website_64"]
    legacy = {r["sample_id"] for r in history if r["study"] == "legacy_d2o" and r["split"] == "train" and r["sample_id"]}
    web_tests = {r["sample_id"] for r in web if r["split"] == "test" and r["sample_id"]}
    test = {r["sample_id"] for r in primary if r["split"] == "test"}
    export_hashes = [r["recorded_export_hash_match"] for r in history if "recorded_export_hash_match" in r]
    logs = defaultdict(Counter)
    for r in history:
        if r.get("prediction_membership"):
            logs[r["study"].removeprefix("prediction_log/")][r["prediction_membership"]] += 1
    partitions = []
    for dataset, data in (("D2O 主研究", primary), ("DMSO 对照", dmso)):
        for split in ("train", "validation", "test"):
            subset = [r for r in data if r["split"] == split]
            partitions.append((dataset, split, n_ids(subset), len(subset)))
    parts = [
        "# 白茶数据集泄漏审计",
        "## 历史划分",
        "目录级清单通过 FID、处理谱或采集参数哈希回溯到原始实验，再用送样表的实物身份检查泄漏。"
        "计数按每个实验或每个折独立执行。身份级历史清单可以直接检查身份交集，缺少谱图路径的折无法逐文件校验哈希。",
        table(("实验", "折", "训练", "验证", "测试", "身份未确认", "目录名交集身份", "实物交集身份",
               "平行 1/2 跨集合", "重复 FID/ser", "重复处理谱", "重复 CSV", "来源标签冲突"),
              [list(r.values())[:13] for r in summary
               if r["fold"] in {"", "historical"} and not r["study"].startswith("prediction_log/")]),
        "旧 DeepMID 训练代码的在线验证也从 train_pool 取谱，因此它与训练使用同一来源池。"
        "具体训练和在线验证采样对未逐次持久化。归档 v1.0、v2.1、v3.0 的 D2O 预测可查看测试文件名，"
        "训练端完整名单只有带 holdout_dirs.json 的版本可逐项核查。旧目录级切分也包含早期参考、标签冲突或方法不同的记录。",
        table(("结果目录下的历史预测", "与留出名单相符", "只见于预测", "只见于留出名单"),
              [(name, c["matches"], c["test_log_only"], c["planned_only"]) for name, c in logs.items()]),
        "旧 H5 的训练配置记载二元交叉熵，模型权重文件本身无身份划分表。双路线 bundle.json 记载 8192 点 D2O 输入、"
        "划分种子 42 和按茶类在验证集选取的步数。模型的划分证据取自保留的目录名单、身份名单和预测记录。",
        f"网站历史测试 {len(web_tests)} 个已确认身份中，有 {len(web_tests & legacy)} 个曾在旧 D2O CNN 的训练目录中出现。"
        f"双路线第一轮保留的测试导出哈希可与现有 CSV 复核，匹配 {sum(export_hashes)}/{len(export_hashes)}。"
        "历史独立身份分组的同折结果与跨实验反复使用同一批测试身份是两个口径。",
        "分组实验、参考库、配对溶剂的已保存名单和折见 historical_split_summary.csv。"
        "仅保存指标或预测的增强、相邻年份调参及其他复跑，无法从输出恢复完整逐谱成员。"
        "这些程序复用了已有分组队列或留出身份，每次运行的实际输入文件仍需独立记录。",
        "## 新清单",
        table(("数据集", "子集", "独立身份", "谱图"), partitions),
        "两种溶剂共用一张按实物身份固定的划分表。新清单各子集之间的实物身份、原始采集哈希和处理信号哈希交集均为 0。"
        f"主 D2O 测试的 {len(test)} 个身份中有 {len(test & web_tests)} 个沿用网站历史留出，"
        f"{len(test & legacy)} 个出现在旧 D2O CNN 训练记录中。它们适合受控的历史复核，独立外部验证需要新实物身份。",
        "旧目录级训练、在线验证和留出清单需要重整。两条路线可以共读 d2o_primary_manifest.csv，"
        "按划分字段取样并沿用现有预处理和模型实现。旧模型、划分、预测和原始文件保留。",
    ]
    (out / "data_leakage_check.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
