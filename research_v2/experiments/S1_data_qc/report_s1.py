"""Summarize analytical QC and traceable S1 decisions without fitting models."""

from collections import Counter
import json
import sys

import numpy as np
import scipy
import matplotlib
import sklearn

from freeze_inputs import (OUT, ROOT, PROVENANCE, digest, file_record, parameters,
                           read_csv, verify, write_csv, write_json)
from spectral_qc import read_fid

LABELS = {
    "anchor_drift_gt_0.02_ppm": "至少一个相对锚点偏离超过 0.02 ppm",
    "baseline_span_rel_peak": "基线起伏超出本域 3 倍稳健标准差",
    "primary_fwhm_hz": "主锚点表观线宽超出本域 3 倍稳健标准差",
    "residual_water_peak_ratio": "残水峰高比超出本域 3 倍稳健标准差",
    "phase_lineshape_proxy": "两个或更多锚点有相位代理异常",
    "processing_scale_exponent_outlier": "Bruker 处理强度指数离群",
    "snr_below_10": "主锚点 SNR 低于 10",
}


def text_file(name, paragraphs):
    (OUT / name).write_text("\n\n".join(paragraphs) + "\n", encoding="utf8")


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in row) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def metric(rows, field, digits=3, factor=1):
    values = [float(r[field]) * factor for r in rows if r[field] not in ("", None)]
    if not values:
        return "无"
    q1, mid, q3 = np.percentile(values,[25,50,75])
    return f"{mid:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]（n={len(values)}）"


def ranges(rows, field):
    values = sorted({float(r[field]) for r in rows if r[field]})
    return f"{values[0]:.8g}" if len(values) == 1 else f"{values[0]:.8g} 至 {values[-1]:.8g}"


def source_review(snapshot, sources, by_id):
    review = []
    key = {r["experiment_id"]: r["blind_id"] for r in read_csv(PROVENANCE / "blind_id_key.csv")}
    flagged_pairs = read_csv(OUT / "flagged_pairs.csv")
    pair_refs = {blind: item["pair_id"] for item in flagged_pairs for blind in (item["blind_rep1"], item["blind_rep2"])}
    for s in sources:
        eid = s["experiment_id"]
        blind = key.get(eid, "")
        if blind:
            qc = by_id[blind]
            flags = qc["qc_flags"]
            decision = "retained_pending_targeted_review" if flags or blind in pair_refs else "retained_screened"
            reason = "; ".join(x for x in (
                "identity and source file checks passed", flags,
                f"flagged technical pair {pair_refs[blind]}" if blind in pair_refs else ""
            ) if x)
            if qc["imaginary_status"] != "readable":
                reason += "; no usable imaginary component, phase conclusion limited"
                decision = "retained_pending_targeted_review"
        elif s["parse_status"] == "identity_conflict":
            decision, reason = "quarantine_existing", s["description"]
        elif s["parse_status"] == "solvent_conflict":
            decision, reason = "quarantine_existing", "explicit source and acquisition solvent disagree"
        elif s["dataset"] == "dmso_comparison":
            decision, reason = "separate_dmso_file_verified", "independent DMSO control, outside S1 analytical QC"
        elif s["dataset"] == "method_only":
            decision, reason = "separate_method_experiment", "experimental date or pulse sequence outside primary scope"
        else:
            decision, reason = "excluded_existing_rule", s["qc_status"] + "; " + s["parse_status"]
        review.append(dict(experiment_id=eid, blind_id=blind, sample_id=s["sample_id"], decision=decision, reason=reason,
                           status="awaiting_reviewer_signoff" if blind else "disposition_carried_from_existing_rules",
                           flagged_pair=pair_refs.get(blind, ""), processing_path=s["processed_path"]))
    write_csv(OUT, "qc_decisions.csv", review)
    special = next(r for r in sources if r["experiment_id"] == "20221024/11")
    raw = ROOT.parent / special["raw_path"]
    acq = parameters(ROOT.parent / special["acqus"])
    recovery = read_fid(raw, acq)
    verify(not special["processed_path"] and not special["procs"], "Recovered spectrum unexpectedly present")
    excluded = [r for r in sources if r["experiment_id"] in snapshot["quarantined_identity_conflicts"]]
    text_file("identity_conflicts.md", [
        "# S1 身份冲突、缺失与恢复核验",
        f"Excel 的 54 个身份键均唯一。重新核对了 {len(sources)} 条原始记录的日期与实验号、目录、仪器参数、标题、"
        "登记单元格、平行号及适用源文件的哈希。主清单和 DMSO 对照均未使用下列冲突谱。",
        table(("实验号", "目录候选", "原谱标题候选", "Word 候选", "文档证据", "处理"),
              [(r["experiment_id"], r["direction_candidate"], r["title_candidate"], r["docx_candidate"],
                r["docx_source"], "隔离，等待原始记录确认") for r in excluded]),
        "9 月 22 日的错位段为 17–20 和 32–38 号。10 月 24 日 26/30 号同时存在 1 年和 7 年的互换证据。"
        "登记标签维持现行分类规则，待原装管或实验记录确认。",
        "## 缺谱与可恢复性",
        "- **YZ_GF_7Y_FD** 有登记，275 条记录中没有可确认身份的实验。",
        "- **SM_DY_1Y_FZ** 对应 20221013/23–24 的处理实部，但两条都缺配套 procs。20221013/25 也缺 procs。"
        "这三条原始目录均缺可用 FID，优先寻找仪器原件、配套处理记录或补测，继续隔离。",
        f"- **20221024/11** 由 Word 截图及登记关联到 {special['sample_id']} 平行 1，仪器文件定位为 {special['acqus_instrument_id']}。"
        f"FID 为 {recovery['fid_bytes']} 字节，按 TD={recovery['fid_td']}、BYTORDA={acq['BYTORDA']}、DTYPA={acq['DTYPA']}、"
        f"AQ_mod={acq['AQ_mod']} 读到 {recovery['fid_complex_points']} 个复点。GRPDLY={acq.get('GRPDLY')}，"
        f"FID 尾/前段 RMS 比 {recovery['fid_late_early_rms_ratio']:.4g}。不存在配套的 pdata/1/1r 或 procs。"
        "结构上具备从 FID 在副本重处理的条件，实际峰质量、相位、校准及收录仍待人员确认。"
        f"本次只读取，FID SHA-256 为 {special['raw_sha256']}。",
        "- **20230410/1** 溶剂来源冲突，维持隔离。Excel Sheet2 的 N5/N6 冲突仍以 Sheet1 编号表和可追溯记录为依据。",
        "## 字节级重复",
        table(("对象与哈希", "实验号"), [(k, "、".join(v)) for k,v in snapshot["duplicate_source_payloads"].items()]),
        "重复仅见于早期参考/提取实验。两套获批清单合计的 157 条原始采集与处理谱各有唯一的对应哈希。",
        "[原始实验追溯表](provenance/source_trace.csv) · [复核决定](qc_decisions.csv) · [原审计异常表](../../../sample_audit/unresolved_samples.csv)",
    ])
    return review


def domain_report(rows, pairs, params):
    ds = sorted({r["domain"] for r in rows})
    domains = {d: [r for r in rows if r["domain"] == d] for d in ds}
    parallel = {d: [r for r in pairs if r["domain"] == d] for d in ds}
    ac = {d: [r for r in params if r["domain"] == d] for d in ds}
    cols = [
        ("主锚点位置 (ppm)", "a326_ppm", domains, 5, 1), ("主锚点表观线宽 (Hz)", "primary_fwhm_hz", domains, 3, 1),
        ("主锚点 SNR（9.15–9.45 ppm 噪声窗）", "primary_snr", domains, 0, 1),
        ("最大相对锚点偏移 (ppm)", "max_anchor_abs_drift_ppm", domains, 4, 1),
        ("残水峰高比 (%)", "residual_water_peak_ratio", domains, 2, 100),
        ("基线 P95–P5 / 非水峰 (%)", "baseline_span_rel_peak", domains, 2, 100),
        ("宽区域积分保留比例 (%)", "broad_region_area_ratio", domains, 1, 100),
        ("归一化后谱积分 (ppm × 相对强度)", "normalized_area", domains, 4, 1),
        ("技术平行 Pearson r", "pearson", parallel, 3, 1),
        ("峰偏移诊断的最佳 Pearson r", "pearson_best_diagnostic_lag", parallel, 3, 1),
        ("技术平行余弦相似度", "cosine", parallel, 3, 1),
        ("技术平行 RMSE", "rmse_norm", parallel, 4, 1),
        ("技术平行单位 L2 距离", "distance_unit_l2", parallel, 3, 1),
        ("技术平行全谱面积相对差 (%)", "normalized_total_area_rel_diff", parallel, 1, 100),
        ("平行对可用峰窗最大位移差 (ppm)", "max_reliable_peak_delta_ppm", parallel, 4, 1),
        ("平行对可用窗口 CV 中位 (%)", "paired_window_cv_median", parallel, 1, 100),
    ]
    text_file("domain_comparability.md", [
        "# S1 采集域可比性",
        table(("采集日", "库位", "原始 SOLVENT", "主谱 / 实物", "明确平行对"),
              [("2022-10-13","福州","H2O+D2O_salt", "51 / 26", len(parallel["20221013"])),
               ("2022-10-24","福鼎","D2O_salt", "49 / 26", len(parallel["20221024"]))]),
        "两域均用 noesygppr1d、¹H、相同的 NS 和 DS，并使用同一 Bruker 处理谱网格。"
        "日期、库位和配方完全共变，QC 只支持讨论联合采集域的描述性差异。"
        "RG、TE、相位和处理指数在域内变化，跨域定量需要统一校准与桥接样品。",
        table(("仪器项目", *ds), [(f, *(ranges(ac[d], f) for d in ds)) for f in
              ("acqus_NS", "acqus_DS", "acqus_RG", "acqus_TE", "acqus_TD", "acqus_BF1", "acqus_GRPDLY",
               "procs_PHC0", "procs_PHC1", "procs_SW_p", "procs_SI", "procs_SF", "procs_OFFSET", "procs_WDW",
               "procs_LB", "procs_GB", "procs_FT_mod", "procs_BC_mod", "procs_NC_proc")]),
        "相位参数以记录的角度报告，实际相位须结合谱线。TE 单位 K，SW_p 为 Hz，"
        "BF1、SF 为 MHz，OFFSET 为 ppm。RG、NC_proc 和 WDW 等保留仪器值。",
        "## 质量与重复性",
        "下表报告中位数 [Q1, Q3] 与实际分母。谱级指标有技术重复，未作独立性检验或显著性推断。",
        table(("指标", *ds), [(name, *(metric(data[d],field,digits,factor) for d in ds))
                               for name,field,data,digits,factor in cols]),
        "两域具备相同谱轴和序列这一基本比较条件，技术重复性与主峰表观线宽仍有域间差异。"
        "锚点及信号差异还可能受残峰叠加、归一化尺度、提取与相位影响。"
        "建议先核对配方、校准和制备记录，再用同一提取物跨日及跨配方交叉测量。",
        "[逐谱参数](acquisition_processing_parameters.csv) · [图表](figures/replicate_domain_distributions.png) · [平行谱分析](qc_pairs.csv)",
    ])


def main_report(snapshot, rows, pairs, splits, decisions):
    alerts = Counter(flag for r in rows for flag in r["qc_flags"].split(";") if flag)
    flagged = sum(bool(r["qc_flags"]) for r in rows)
    retained_review = sum(r["decision"]=="retained_pending_targeted_review" for r in decisions)
    count_pairs = sum(bool(p["pair_review_flags"]) for p in pairs)
    no_shift = sum(float(p["pearson"]) < .50 for p in pairs)
    low_shift = sum(float(p["pearson_best_diagnostic_lag"]) < .50 for p in pairs)
    dist = read_csv(OUT / "sample_distribution.csv")
    imag = sum(r["imaginary_status"] == "readable" for r in rows)
    notes = [
        "# DeepMID-TeaAge｜S1 数据身份与 NMR 质量核验",
        "**结论：数据谱系与划分核验通过。建议暂缓进入正式 S2，先由 NMR 人员复核技术平行差异及异常处理参数。** "
        "本轮完成 S1 计算筛查和匿名图谱初审。全部原清单继续保留，独立人员的阅谱签核仍待完成。",
        "## 数据冻结与身份",
        f"- 两份 manifest 的 SHA-256 与批准方案一致。重新核验 {snapshot['registration_count']} 个登记实物、"
        f"{snapshot['acquisitions']} 条原始实验、{snapshot['confirmed_identity_count']} 个可确认实物身份。"
        "主 D₂O 为 100 条、52 个实物，DMSO 独立清单 57 条、35 个实物。"
        "按先前审计的更宽文件级口径，含方法比较在内为 D₂O 106 条、DMSO 68 条。",
        "- 主谱 100/100 均有匹配的 acqus、procs、FID、1r，原机实验号与清单一致。"
        f"100/100 正常解码，FID 结构完整，{imag}/100 有可读 1i。S1 测量 QC 未排除任何主谱。"
        "本轮对 DMSO 核验了身份、文件与哈希。",
        "- 13 条年份冲突维持隔离。YZ_GF_7Y_FD 无可确认实验，SM_DY_1Y_FZ 缺可用 D₂O 处理谱。"
        "20221024/11 保留结构可读的原始 FID，可考虑从副本处理并单独验收。",
        "- 新主清单训练、验证、历史留出分别为 25 / 9 / 18 个实物，对应 48 / 17 / 35 条谱。"
        "两种溶剂清单跨子集的实物 ID、原始采集哈希、处理谱哈希交集均为零。"
        "历史测试 18 个身份与归档相同。相比历史网站首轮，训练与验证分别重合 19 / 25、3 / 9。",
        "[数据快照](data_snapshot.json) · [身份追溯](provenance/source_trace.csv) · [待复核实验](identity_conflicts.md)",
        "### 九类独立实物",
        table(("茶类/年份","登记","D₂O 实物","D₂O 谱","DMSO 实物","开发实物","训练 / 验证 / 历史留出"),
              [(r["cell"],r["registered"],r["primary_ids"],r["primary_scans"],r["dmso_ids"],r["development_ids"],
                "/".join(r[k] for k in ("train_ids","validation_ids","test_ids"))) for r in dist]),
        "## 逐谱质量",
        f"主谱逐条完成机器指标和匿名缩图初读。**{flagged}/100** 触发逐谱提示。"
        f"结合异常平行对或虚部缺失后，**{retained_review}/100** 在决策表中标记优先复核。"
        "一条谱可命中多项。主锚点 SNR<10 为 0 条，此 SNR 只反映强峰在指定安静窗的估算值。",
        table(("警报", "条数"), [(LABELS.get(k,k), n) for k,n in alerts.most_common()]),
        "三处锚点是盲态 pilot 确定的相对峰位，尚未确认独立参考物。3.262 ppm 主锚点偏移均小于 0.02 ppm，"
        "较多警报来自 3.532 和 6.919 ppm。邻近窄峰会影响锚点匹配。Q057 的 NC_proc=26，"
        "换算强度显著偏大，且原目录缺 1i，应核对原始处理记录。Q076 有局部相位代理警报，Q012 的残水峰高比触发警报。"
        "这些代理指标支持定位复核对象，实际相位和峰形由专业阅谱人员确认。",
        "[逐谱 QC](qc_spectra.csv) · [处理说明](nmr_processing_notes.md) · [每谱决定](qc_decisions.csv)",
        "## 平行样一致性与采集域可比性",
        f"48 对都由独立采集的平行 1/2 和同一实物组成。Pearson 中位数为 {metric(pairs,'pearson')}，"
        f"其中 **{no_shift}/48 对 r<0.50**。共 {count_pairs} 对进入优先复核，包含域内稳健异常与描述性低相关提示。"
        f"允许单一整体平移 ±0.02 ppm 做诊断后，最佳 r 中位数为 {metric(pairs,'pearson_best_diagnostic_lag')}，"
        f"仍有 **{low_shift}/48 对 r<0.50**。最佳相关是对这同一对谱搜索得到的上界，未修改谱图。",
        "福州 2022-10-13 的 25 对中位 r 为 0.430，福鼎 2022-10-24 的 23 对为 0.632。四个单谱实物仅参与逐谱 QC。"
        "P29/P31 的原全谱相关最低，但小幅平移后明显改善。P36 和 P38 的最佳 r 仍分别只有 0.477 和 0.454，"
        "其中 P36 的相对面积和局部积分 CV 也异常。优先复核这两对的取样、参考峰、浓度与 pH、"
        "相位及单个主峰在归一化中的影响。",
        "两域使用同序列和网格，NS、DS 相同，具备基础谱轴可比性。日期、库位和配方完全共变，"
        "当前仅能解释为联合域差异，不能估计独立库位、日期、配方或品牌效应。",
        "[平行指标](qc_pairs.csv) · [异常平行清单](flagged_pairs.csv) · [两域对照](domain_comparability.md) · [平行分布图](figures/replicate_domain_distributions.png)",
        "## 下一阶段分折可行性",
        f"- 34 个开发实物每格 3–4 个。三个种子的 3×2 检查得到 {splits['outer_fold_total']} 个外折和 "
        f"{splits['inner_fold_total']} 个内折，每个训练侧与验证侧均覆盖九格。18 个历史测试身份从所有开发折排除。",
        f"- 需要每格至少两个不同实物的 DeepMID 正对，在 {splits['outer_pair_feasible_count']}/9 外层训练折和固定 25/9 "
        f"划分可构建，在 {splits['inner_pair_feasible_count']}/18 内层训练折满足所有九格。"
        "固定 25/9 可作既定的配对验证，替代的固定参数外层评价需事前登记。"
        "若确认有共享生产批次或母样，应按更高层级重算折的覆盖。",
        "[分折检查及成员](split_check.json)",
        "## 未解决问题与 S2 建议",
        "1. 由未见标签的 NMR 阅谱人员复核技术警报、低一致平行对及 Q057 的处理指数。在可用时核查配套 FID、"
        "校准、相位、实验顺序及提取液来源，并选代表性平行对在副本上试统一处理。",
        "2. 核实两天提取介质、pH、参考物和技术平行的制备关系，尽可能补同一提取物跨日及跨配方的桥接记录。"
        "原装管证据未解决前保留身份冲突，11 号 FID 单独安排重处理及验收。",
        "3. 负责人确认上述复核结果及可接受的技术重复性后，再批准进入 S2，或批准范围明确的探索。"
        "现有结果支持定位质量问题及规划分折，暂不支持直接合并两个域进行年份解释。",
        "**验收状态**　谱系、九格、48 对、域混杂、划分交集与分折检查已完成。独立阅谱签核及技术一致性原因待核。"
        "本次执行止于 S1，提交负责人审阅。",
    ]
    text_file("S1_REPORT.md", notes)


def final_verify(snapshot, sources):
    for ref in snapshot["input_files"] + snapshot["provenance_files"] + snapshot["code_files"]:
        verify(digest(ROOT.parent / ref["path"]) == ref["sha256"], f"Frozen file changed: {ref['path']}")
    for r in sources:
        for path_key, hash_key in (("acqus","acq_sha256"),("procs","procs_sha256"),("raw_path","raw_sha256"),
                                    ("processed_path","spectrum_sha256"),("imaginary_path","imaginary_sha256")):
            if r[path_key]:
                verify(digest(ROOT.parent / r[path_key]) == r[hash_key], f"Source file changed: {r[path_key]}")
    write_json(OUT / "execution_verification.json", dict(
        frozen_inputs_intact=True, canonical_sources_intact=True,
        analysis_code=[file_record(p) for p in sorted(OUT.glob("*.py"))],
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                      matplotlib=matplotlib.__version__, sklearn=sklearn.__version__),
        outputs=[file_record(p) for p in sorted(OUT.glob("*")) if p.is_file() and p.name!="execution_verification.json"],
        figures=[file_record(p) for p in sorted((OUT / "figures").glob("*.png"))],
    ))


def main():
    snapshot = json.loads((OUT / "data_snapshot.json").read_text(encoding="utf8"))
    splits = json.loads((OUT / "split_check.json").read_text(encoding="utf8"))
    rows, pairs, params = [read_csv(OUT / name) for name in ("qc_spectra.csv","qc_pairs.csv","acquisition_processing_parameters.csv")]
    sources = read_csv(PROVENANCE / "source_trace.csv")
    verify(len(rows)==100 and len(pairs)==48 and len(sources)==275, "Incorrect S1 coverage")
    decisions = source_review(snapshot, sources, {r["blind_id"]:r for r in rows})
    domain_report(rows, pairs, params)
    main_report(snapshot, rows, pairs, splits, decisions)
    final_verify(snapshot, sources)
    print("S1 report and input integrity verification completed")


if __name__ == "__main__":
    main()
