"""Compare the frozen-validation runs and verify C outputs before handoff."""

from common import AB, OUT, SEEDS, audit_frozen_sources, hash_file, read_csv, read_json, require
from common import write_csv, write_json, write_md


def main():
    version, _, frozen = audit_frozen_sources()
    audit_file = OUT/"baseline_source_audit.json"
    require(frozen==read_json(audit_file)["verified_reference_files"],"A/B source changed during C")
    train,validation,test = [set(version["fixed_membership"][s]) for s in ("train","validation","test")]
    require((len(train),len(validation),len(test))==(25,9,18) and
            not (train&validation or train&test or validation&test), "Fixed membership check failed")

    c1 = read_csv(OUT/"c1_metrics.csv")
    c1_rows = read_csv(OUT/"c1_predictions.csv")
    c2 = read_csv(OUT/"c2_feature_effects.csv")
    c2_folds = read_csv(OUT/"c2_stability_folds.csv")
    cfg2 = read_json(OUT/"c2_config.json")
    c3 = read_json(OUT/"c3_summary.json")
    c3_replay = read_csv(OUT/"c3_replay_predictions.csv")
    c3_original = read_csv(OUT/"c3_validation_scores.csv")
    require(len(c1_rows)==9 and {r["sample_id"] for r in c1_rows}==validation, "C1 validation mismatch")
    require(len(c2)==192 and len(c2_folds)==25*64 and
            {r["left_out_training_sample_id"] for r in c2_folds}==train and
            set(cfg2["train_ids"])==train and not cfg2["validation_ids"],"C2 training-only check failed")
    require(len(c3_original)==len(c3_replay)==27 and
            all({r["sample_id"] for r in rows if r["seed"]==str(s)}==validation
                for s in SEEDS for rows in (c3_original,c3_replay)),"C3 validation mismatch")
    require(len(read_csv(OUT/"c3_replay_loss.csv"))==2700,"Missing replay loss")
    require(len(read_csv(OUT/"c3_archived_model_pair_scores.csv"))==501,"Missing score rows")

    all_b = read_csv(OUT/"baseline_metrics_all_seeds.csv")
    baseline_dimensions = {
        r["experiment_id"]: {g:d["model_features"] for g,d in
            read_json(AB/"model_configs"/f"{r['experiment_id']}.json")["grade_models"].items()}
        for r in all_b if r["grade"]=="ALL"
    }
    c1_dimensions = {g:d["output_dim"] for g,d in read_json(OUT/"c1_config.json")["grades"].items()}
    comparisons = []
    for row in all_b + [r for r in c1 if r["experiment_id"]!="B1_seed42"]:
        eid = row["experiment_id"]
        method = row.get("method","C1")
        input_dim = dict(B1=64,B2=8192,B3=8192,B4=64,B5=8192,C1=128)[method]
        grade_dimensions = c1_dimensions if method=="C1" else baseline_dimensions[eid]
        effective = (grade_dimensions[row["grade"]] if row["grade"]!="ALL" else
                    "/".join(str(grade_dimensions[g]) for g in ("YZ","MD","SM")))
        comparisons.append(dict(experiment_id=eid,method=method,role="B_archive" if method.startswith("B") else "C1_comparison",
            seed=row.get("seed",42),scope="fixed_validation",input_dim=input_dim,
            effective_dim=effective,
            **{k:row[k] for k in ("grade","n","correct","accuracy","macro_f1","balanced_accuracy",
                                  "recall_1Y","recall_3Y","recall_7Y","1Y_to_3Y","3Y_to_1Y","3Y_to_7Y","7Y_to_3Y",
                                  "1Y_to_7Y","7Y_to_1Y")},
            historical_test_evaluated=0,development_manifest_sha256=version["development_manifest_sha256"]))
    write_csv(OUT,"C_EXPERIMENT_COMPARISON.csv",comparisons)
    write_csv(OUT,"C_experiment_registry.csv",[
        dict(experiment_id=e,scope=s,implementation=i,configuration=c,result=r,configuration_sha256=hash_file(OUT/c))
        for e,s,i,c,r in [
            ("C0_baseline_audit","baseline archive","audit_baselines.py","baseline_source_audit.json","BASELINE_ANALYSIS.md"),
            ("C1_svm128_seed42","fixed development","run_c1.py","c1_config.json","C1_64_vs_128_REPORT.md"),
            ("C2_train_only_feature_analysis","training only","run_c2.py","c2_config.json","C2_FEATURE_ANALYSIS.md"),
            ("C3_B5_loss_replay","fixed development diagnostics","replay_deepmid.py",
             "deepmid_replays/config.json","C3_DEEPMID_DIAGNOSIS.md")]])
    n_agree=sum(r["same_predictions"] for r in c3["replay_verification"])
    max_delta=max(r["max_abs_validation_pair_delta"] for r in c3["replay_verification"])
    loss_changes=[r["last30_mean"]-r["first30_mean"] for r in c3["loss_summary"]]
    baseline_md=OUT/"BASELINE_ANALYSIS.md"
    body=baseline_md.read_text(encoding="utf8").partition("\n\n## C3 交叉核验\n\n")[0].rstrip()
    baseline_md.write_text(body+"\n\n## C3 交叉核验\n\n"+
        f"本轮回放与归档共 {n_agree}/27 个预测一致，逐对分差最大为 {max_delta:.9g}。"
        f"九条训练曲线中有 {sum(d<0 for d in loss_changes)}/9 条的后 30 步平均损失低于前 30 步。"
        "配对正负分数、校验结果和损失范围见 C3。 [C3 诊断](C3_DEEPMID_DIAGNOSIS.md)\n",encoding="utf8")
    write_md("NEXT_STAGE_DECISION.md",[
        "# 第二轮决策与待批准实验",
        "保留 **64 段线性 SVM** 为当前主基准，PCA-SVM 为传统方法对照。下一轮只建议执行一次 **整体谱图对齐后再走 64 段 SVM** 的对照，待项目负责人批准后启动。",
        "## 本轮决策",
        "- **128 段暂不继续。** 相同 25/9 开发划分下，64 段 7/9（Macro-F1 77.5%），128 段 5/9（56.7%）。"
        "128 段未改善银针，白牡丹和寿眉各新增一条 7→3。\n"
        "- **特征筛选暂缓。** 银针第 14 段在 7/8 个留一训练折进入前八，白牡丹第 47 段及寿眉第 24 段分别为 9/9、8/8。"
        "这些谱段供解释和后续复核，当前样本、冗余与采集域条件不足以确定删段方案。\n"
        "- **DeepMID 保留为探索性对照。** 三个种子命中 3/9、3/9、5/9。真实 3 年分别只命中 0、0、1 条。"
        "小分差和不同种子的个体预测波动支持暂停增加层数或更换损失。\n"
        "- **继续记录银针相邻年份混淆。** B1/C1 都出现 YZ_GF_1Y_FZ 的 1→3，B3 改对该样品同时新增 YZ_GF_3Y_FD 的 3→7。"
        "将两条银针与 B1、B3、C1 共错的 SM_DY_3Y_FD 一并用于预设的逐实物对照。保留样品、原标签与 QC 记录。",
        "## 待批准的单因素对照",
        "S1 的 48 对技术平行谱在 ±0.02 ppm 以内搜索最佳单一位移时，Pearson 中位数从 0.535 到 0.751。"
        "这是同对谱搜索所得的描述性上界，且所有 48 对的汇总含不同数据用途。仅用该结果提出对齐假设。"
        "下一轮参考谱只能从 25 个训练实物生成，位移估计采用与年龄无关的统一规则。 [S1 质量报告](../S1_data_qc/S1_REPORT.md)",
        "冻结同一公共非水区、±0.02 ppm 位移上限、插值及边界规则。用一个训练内确定的模板和同一规则处理各条开发谱，"
        "再按实物平均。对照分支保持无对齐，其余 64 段特征、归一化、SVM 参数、Seed 42 和 25/9 身份完全一致。"
        "先在训练平行对上记录位移和一致性，再一次性对比验证的 Macro-F1、三个茶类和九个实物的预测变化。"
        "若位移集中在边界或训练平行一致性无实质改善，则如实记录。单条验证样品变化只作为个案。",
        "本轮已暂停。历史 18 个测试实物继续保留到最终模型和流程冻结后评价。",
        "交付索引：[基准复盘](BASELINE_ANALYSIS.md)、[C1](C1_64_vs_128_REPORT.md)、[C2](C2_FEATURE_ANALYSIS.md)、"
        "[C3](C3_DEEPMID_DIAGNOSIS.md)、[固定验证实验对比](C_EXPERIMENT_COMPARISON.csv)、[登记与配置](C_experiment_registry.csv)。"])
    required = ["BASELINE_ANALYSIS.md","C1_64_vs_128_REPORT.md","C2_FEATURE_ANALYSIS.md","C3_DEEPMID_DIAGNOSIS.md",
                "C_EXPERIMENT_COMPARISON.csv","NEXT_STAGE_DECISION.md"]
    require(all((OUT/p).is_file() and (OUT/p).stat().st_size>0 for p in required),"Missing deliverables")
    output_hashes={p.relative_to(OUT).as_posix():hash_file(p)
                   for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="C_INTEGRITY.json"}
    write_json(OUT/"C_INTEGRITY.json",dict(source_commit=version["worktree_commit"],
        development_manifest_sha256=version["development_manifest_sha256"],source_baseline_audit_sha256=hash_file(audit_file),
        fixed_sizes=[25,9,18],intersections=0,original_baseline_artifacts_verified_unchanged=True,
        historical_test_spectra_or_predictions_used=False,outputs=output_hashes))
    print(f"Integrity passed. C1={len(c1_rows)} predictions, C2={len(c2)} segments, C3={n_agree}/27 replay agreements.")


if __name__ == "__main__":
    main()
