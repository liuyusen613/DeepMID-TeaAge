"""Reconcile every B record before moving to C1–C3."""

from statistics import median

from common import (AB, OUT, GRADES, SEEDS, audit_frozen_sources, read_csv,
                    score_rows, table, write_csv, write_json, write_md)


def main():
    version,runs,hashes=audit_frozen_sources()
    predictions,metrics=[],[]
    for key,r in runs.items():
        predictions.extend(dict(experiment_id=key,method=r["method"],seed=r["seed"],**p) for p in r["predictions"])
        metrics.extend(dict(experiment_id=key,method=r["method"],seed=r["seed"],**m) for m in score_rows(r["predictions"]))
    write_csv(OUT,"baseline_predictions_all_seeds.csv",predictions)
    write_csv(OUT,"baseline_metrics_all_seeds.csv",metrics)
    write_json(OUT/"baseline_source_audit.json",dict(
        experiment_id="C0_baseline_audit",source_commit=version["worktree_commit"],
        development_manifest_sha256=version["development_manifest_sha256"],
        verified_reference_files=hashes,verified_baseline_runs=list(runs),historical_test_accessed=False,
        passed=True,b5_original_per_step_training_loss_available=False,
    ))
    aggregate=[]
    for key,r in runs.items():
        by=score_rows(r["predictions"])
        a=by[0]
        aggregate.append((r["method"],r["seed"],f'{a["correct"]}/9',f'{a["accuracy"]:.1%}',
                          f'{a["macro_f1"]:.1%}',f'{a["balanced_accuracy"]:.1%}',
                          *(f'{t["correct"]}/3' for t in by[1:]),a["1Y_to_3Y"],a["3Y_to_1Y"],a["3Y_to_7Y"],a["7Y_to_3Y"]))
    year_three=[]
    for seed in SEEDS:
        r=runs[f"B5_seed{seed}"]["predictions"]
        age3=[s for s in r if s["true_year"]=="3Y"]
        year_three.append((seed,sum(x["predicted_year"]=="3Y" for x in r),
                           sum(x["correct"] for x in age3),
                           *(next(s["predicted_year"] for s in age3 if s["grade"]==g) for g in GRADES),
                           f'{median(s["top_gap"] for s in r):.6f}'))
    write_md("BASELINE_ANALYSIS.md",[
        "# 第一轮 B1–B5 复盘",
        "B4 和 B5 的 42、137、2026 三个种子都实际完成。逐项对照了实验台账、配置摘要、运行结果、日志、模型与预测导出，"
        "九个运行均使用同一 25/9 划分。81 条验证预测来自对同一 9 个实物的重复评估。"
        "B1–B3 按原方案各有一个正式种子，基准对同一输入的重复拟合检查已通过。历史 18 个实物未参与本轮复盘计算。",
        table(("方法","种子","命中","Accuracy","Macro-F1","Balanced Accuracy","银针","白牡丹","寿眉",
               "1→3","3→1","3→7","7→3"),aggregate),
        "B1 和 B3 同为 7/9，B1 的 Macro-F1 为 77.5%，B3 为 75.0%。B1 将银针 1 年判为 3 年，"
        "B3 改判正确这份银针，同时将 3 年银针判成 7 年。两个方法都把寿眉 3 年判成 7 年。"
        "九个茶类×年份格各只有一个验证实物，一份样品就能使准确率变化 11.1 个百分点。",
        "B4 的命中为 5、6、6，两个附加种子各有 8/9 项预测和主种子一致。"
        "B5 的命中为 3、3、5，两个附加种子分别仅有 4/9 和 5/9 项与主种子一致。"
        "两者的种子比较基于同一批实物，包括相同总命中却改变了个别预测的情况。",
        "## DeepMID 的 3 年判别",
        table(("种子","全体预测为 3 年","真实 3 年判对（总数 3）","银针 3 年预测","白牡丹 3 年预测","寿眉 3 年预测","全部分差中位"),
              year_three),
        "42 没有把任何样品判为 3 年。137 输出过一次 3 年但命中了错误身份，2026 正确识别一份 3 年白牡丹。"
        "三个种子均对 3 年识别困难，只有 42 完全没有输出 3 年。不能将三个运行合并成 9 个不同的 3 年实物。",
        "B5 日志保留 300 步验证命中与配对 AUC，保存了逐参考分数和训练候选对。"
        "原始逐步训练损失未保存，旧目录级实验中的损失也不对应这九个实物和三个训练配置。"
        "C3 按相同种子和原训练逻辑记录损失，并核对回放与原归档。 [C3 配对分数与训练曲线](C3_DEEPMID_DIAGNOSIS.md)",
        "[逐实物与种子](baseline_predictions_all_seeds.csv) · [复算指标和错向](baseline_metrics_all_seeds.csv) · [来源哈希](baseline_source_audit.json) · [B 阶段原报告](../A_B_baseline/BASELINE_REPORT.md)",
    ])
    print("All 9 archived B runs verified, including B4/B5 seed 137 and 2026.",flush=True)


if __name__=="__main__":
    main()
