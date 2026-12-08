"""Reconcile A/B run artifacts and report only fixed validation results."""

from collections import Counter
from itertools import permutations
from statistics import median

from prepare_dataset import OUT, S1, hash_file, read_csv, read_json, require, write_csv, write_json
from run_baseline import BASELINES, CONFIG_DIR, GRADES, MAIN_SEED, SEEDS, YEARS, summarize

MATRIX_DIR = OUT / "confusion_matrices"


def markdown_table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(x).replace("|","\\|") for x in row) + " |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*(line(r) for r in rows)])


def pct(number):
    return f"{number:.1%}"


def load_runs(data):
    runs, configs, reg = {}, {}, []
    for method, (title, _) in BASELINES.items():
        seeds=SEEDS if method in {"B4","B5"} else (MAIN_SEED,)
        for seed in seeds:
            key=f"{method}_seed{seed}"
            f=OUT/"run_results"/f"{key}.json"
            c=CONFIG_DIR/f"{key}.json"
            record=read_json(f)
            cfg=read_json(c)
            require(record["config_sha256"]==hash_file(c) and cfg["runner_sha256"]==hash_file(OUT/"run_baseline.py"),
                    f"{key}: run config or program changed")
            require(cfg["dataset_manifest_sha256"]==data["dataset_manifest_sha256"]
                    and cfg["development_manifest_sha256"]==data["development_manifest_sha256"]
                    and cfg["train_ids"]==data["fixed_membership"]["train"]
                    and cfg["validation_ids"]==data["fixed_membership"]["validation"],f"{key}: data mismatch")
            preds=record["predictions"]
            valid_ids={p["sample_id"] for p in preds}
            require(valid_ids==set(cfg["validation_ids"]) and len(valid_ids)==len(preds)==9
                    and all(p["split"]=="validation" for p in preds),f"{key}: invalid predictions")
            require(summarize(preds)==record["metrics"],f"{key}: invalid stored metrics")
            for grade, model in cfg["grade_models"].items():
                path=OUT/model["saved_model"]
                require(hash_file(path)==model["model_sha256"],f"{key}: mismatching model for {grade}")
                if method=="B5":
                    require(hash_file(path.with_name(f"{grade}.references.npy"))==model["reference_sha256"],
                            f"{key}: mismatching reference spectra")
            runs[key],configs[key]=record,cfg
            reg.append(dict(experiment_id=key,method=method,model=title,random_seed=seed,is_primary=seed==MAIN_SEED,
                            status="completed_validation",train_id_count=25,validation_id_count=9,historical_test_evaluated=0,
                            input_features=cfg["input_features"],dataset_manifest_sha256=cfg["dataset_manifest_sha256"],
                            development_manifest_sha256=cfg["development_manifest_sha256"],source_commit=cfg["source_commit"],
                            config=c.relative_to(OUT).as_posix(),config_sha256=hash_file(c),results=f.relative_to(OUT).as_posix(),
                            training_log=f"training_logs/{key}.log",elapsed_seconds=cfg["duration_seconds"]))
    return runs,configs,reg


def primary_outputs(data,runs, configs):
    primary, stability, scores, recall, errors, paired = {}, [], [], [], [], []
    MATRIX_DIR.mkdir(exist_ok=True)
    baseline=runs[f"B1_seed{MAIN_SEED}"]["predictions"]
    baseline_pred={r["sample_id"]:r for r in baseline}
    for method,(title,nominal_dim) in BASELINES.items():
        key=f"{method}_seed{MAIN_SEED}"
        initial=runs[key]["predictions"]
        primary[method]=initial
        s=runs[key]["metrics"]
        cfg=configs[key]
        lead={r["sample_id"]:r["predicted_year"] for r in initial}
        candidates=[r for r in runs.values() if r["method"]==method]
        for r in candidates:
            n=sum(p["predicted_year"]==lead[p["sample_id"]] for p in r["predictions"])
            stability.append(dict(method=method,seed=r["seed"],is_primary=r["seed"]==MAIN_SEED,
                                  prediction_agreement_with_seed42=n/9,agreement_count=n,
                                  deterministic_rerun_verified=method in {"B1","B2","B3"},**r["metrics"]))
        scores.append(dict(method=method,model=title,primary_seed=MAIN_SEED,split="validation",input_features=nominal_dim,
                           model_features_YZ=cfg["grade_models"]["YZ"]["model_features"],
                           model_features_MD=cfg["grade_models"]["MD"]["model_features"],
                           model_features_SM=cfg["grade_models"]["SM"]["model_features"],**s,
                           **{f"{g}_correct":sum(p["correct"] for p in initial if p["grade"]==g) for g in GRADES},
                           stochastic_seeds_evaluated=len(candidates) if method in {"B4","B5"} else 0,
                           deterministic_rerun_verified=method in {"B1","B2","B3"},
                           min_accuracy=min(r["metrics"]["accuracy"] for r in candidates),
                           max_accuracy=max(r["metrics"]["accuracy"] for r in candidates),
                           min_macro_f1=min(r["metrics"]["macro_f1"] for r in candidates),
                           max_macro_f1=max(r["metrics"]["macro_f1"] for r in candidates)))
        for grade in (*GRADES,"ALL"):
            subset=[p for p in initial if grade=="ALL" or p["grade"]==grade]
            c=Counter((p["true_year"],p["predicted_year"]) for p in subset)
            write_csv(MATRIX_DIR,f"{method}_{grade}.csv",
                      [dict(true_year=y,**{f"pred_{p}":c[y,p] for p in YEARS}) for y in YEARS])
            for a,b in permutations(YEARS,2):
                errors.append(dict(method=method,grade=grade,true_year=a,predicted_year=b,count=c[a,b],
                                   true_year_support=sum(c[a,y] for y in YEARS)))
            if grade!="ALL":
                for y in YEARS:
                    support=sum(c[y,p] for p in YEARS)
                    recall.append(dict(method=method,grade=grade,year=y,correct=c[y,y],support=support,recall=c[y,y]/support))
        for p in initial:
            b=baseline_pred[p["sample_id"]]
            require((p["grade"],p["true_year"])==(b["grade"],b["true_year"]),"Inconsistent validation labels across methods")
            paired.append(dict(method=method,sample_id=p["sample_id"],grade=p["grade"],true_year=p["true_year"],
                               b1_prediction=b["predicted_year"],method_prediction=p["predicted_year"],
                               b1_correct=b["correct"],method_correct=p["correct"]))
    write_csv(OUT,"model_comparison.csv",scores)
    write_csv(OUT,"model_stability.csv",stability)
    write_csv(OUT,"class_recall.csv",recall)
    write_csv(OUT,"misclassification_directions.csv",errors)
    write_csv(OUT,"paired_validation_comparison.csv",paired)
    write_csv(OUT,"predictions_by_sample.csv",[
        dict(method=m,seed=MAIN_SEED,dataset_manifest_sha256=data["dataset_manifest_sha256"],**p)
        for m,rows in primary.items() for p in rows
    ])
    write_csv(OUT,"predictions_additional_seeds.csv",[
        dict(method=r["method"],seed=r["seed"],**p) for r in runs.values() if r["seed"]!=MAIN_SEED for p in r["predictions"]
    ])
    return primary, scores, errors, stability


def diff_counts(a,b):
    left={r["sample_id"]:r["correct"] for r in a}
    right={r["sample_id"]:r["correct"] for r in b}
    return sum(left[i] and not right[i] for i in left),sum(right[i] and not left[i] for i in left)


def stability_order(runs):
    spread=max(r["correct"] for r in runs)-min(r["correct"] for r in runs)
    return -min(r["agreement_count"] for r in runs), spread


def plot_confusion(primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    named = ("B1 · 64-bin SVM", "B4 · 64-bin RF", "B5 · DeepMID",
             "B2 · full SVM", "B3 · PCA-SVM")
    fig,axes=plt.subplots(3,5,figsize=(12,7.3),layout="constrained")
    for j,(method,rows) in enumerate(primary.items()):
        for i,grade in enumerate(GRADES):
            ax=axes[i,j]
            subset=[r for r in rows if r["grade"]==grade]
            counts=Counter((r["true_year"],r["predicted_year"]) for r in subset)
            matrix=[[counts[y,p] for p in YEARS] for y in YEARS]
            ax.imshow(matrix,cmap="Blues",vmin=0,vmax=1)
            ax.set_xticks(range(3),list(YEARS),fontsize=8)
            ax.set_yticks(range(3),list(YEARS),fontsize=8)
            ax.tick_params(length=0)
            for row in range(3):
                for col in range(3):
                    n=matrix[row][col]
                    ax.text(col,row,str(n),va="center",ha="center",fontsize=12,color="white" if n else "#526175")
            if i==0:
                ax.set_title(named[j],fontsize=11)
            if j==0:
                ax.set_ylabel(f"{grade} · n=3",fontsize=10)
    fig.suptitle("TeaAge baseline validation confusion matrices  |  Seed 42",fontsize=15)
    fig.supxlabel("Predicted storage age")
    fig.supylabel("Registered storage age")
    fig.savefig(MATRIX_DIR/"overview.png",dpi=170)
    plt.close(fig)


def report(primary,scores,errors,stability,configs,runs):
    ranking=sorted(scores,key=lambda s:(-s["macro_f1"],-s["balanced_accuracy"]))
    leader=ranking[0]
    high=[r for r in ranking if abs(r["macro_f1"]-leader["macro_f1"])<1e-12
          and abs(r["balanced_accuracy"]-leader["balanced_accuracy"])<1e-12]
    names="、".join(r["method"] for r in high)
    deep=primary["B5"]
    close=sum(p["top_gap"]<.01 for p in deep)
    gap=median(p["top_gap"] for p in deep)
    rf_stab=[r for r in stability if r["method"]=="B4"]
    cnn_stab=[r for r in stability if r["method"]=="B5"]
    flatten=Counter((r["true_year"],r["predicted_year"]) for r in errors for _ in range(r["count"]) if r["grade"]=="ALL")
    major=max(flatten.values(),default=0)
    frequent="、".join(f"{x[0][0]}→{x[1][0]}" for x,n in flatten.most_common() if n==major)
    b1_only, b2_only=diff_counts(primary["B1"],primary["B2"])
    b1_only_pc,pc_only=diff_counts(primary["B1"],primary["B3"])
    leader_wrong = "、".join(f'{p["grade"]} {p["true_year"][0]}→{p["predicted_year"][0]}'
                            for p in primary[leader["method"]] if not p["correct"])
    gap_lines=[]
    seed_gaps=[]
    for seed in SEEDS:
        observed=runs[f"B5_seed{seed}"]["predictions"]
        seed_gaps.append((seed,f'{median(r["top_gap"] for r in observed):.6f}',
                          sum(r["top_gap"]<.01 for r in observed)))
    for grade in GRADES:
        grp=[r for r in deep if r["grade"]==grade]
        gap_lines.append((grade,f'{median(r["top_gap"] for r in grp):.6f}',
                          sum(r["top_gap"]<.01 for r in grp),"、".join(r["predicted_year"] for r in grp)))
    rf_order, cnn_order = stability_order(rf_stab), stability_order(cnn_stab)
    if rf_order == cnn_order:
        stable_names="B4 与 B5 在当前稳定性口径并列"
    else:
        stable_names="B4 随机森林" if rf_order<cnn_order else "B5 DeepMID"
    if b1_only>b2_only:
        feature_hint="以本轮固定划分为限，64 段优先作为默认传统对照。"
        next_step="优先做一次全谱 SVM 的小幅整体对齐对照。"
        next_detail="与原 B2 共用 25/9、C、谱轴及其他处理。仅从训练实物建立模板，限制位移在 ±0.02 ppm，比较同一批 9 个验证实物的错向。"
    elif b2_only>b1_only:
        feature_hint="原始全谱本轮命中更多，但仍保留 64 段可解释对照。"
        next_step="优先做一次 64 段到 128 段的对照。"
        next_detail="固定 B1 的 SVM、身份、归一化与分段方式，只改变区间数，核对新增命中是否来自相邻年份。"
    else:
        feature_hint="64 段与原始全谱本轮总命中相同，比较逐实物的得失。"
        next_step="优先做一次全谱 SVM 的小幅整体对齐对照。"
        next_detail="固定 B2 的其余处理与 25/9 划分，只用训练实物建立模板，复核错判变化。"
    if close>=5:
        caution="超过一半验证实物的前两名匹配均分间距小于 0.01，表明这一 B5 权重下年龄排名容易受小分数变化影响。"
    else:
        caution="接近主要集中在报告列出的实物或茶类，可结合逐参考分差和种子变化判断。"
    lines=[
        "# A/B 基准实验报告",
        f"**固定验证集上，{names} 的 Macro-F1 最高。** 主表为种子 42，使用 25 个实物拟合、9 个独立实物验证。"
        "历史 18 个实物只作 A 阶段文件核验，尚未用于模型预测或评价。",
        "## 性能与错误方向",
        markdown_table(("方法","命中数","Accuracy","Macro-F1","Balanced Accuracy","银针","白牡丹","寿眉"),
                       [(s["model"],f'{s["correct"]}/9',pct(s["accuracy"]),pct(s["macro_f1"]),pct(s["balanced_accuracy"]),
                         *(f'{s[f"{g}_correct"]}/3' for g in GRADES)) for s in scores]),
        "验证集每个茶类×年份只有 1 个实物，九格召回只能是 0/1 或 1/1。"
        "各年龄支持均为 3，Accuracy 与按三个年龄等权的 Balanced Accuracy 在此相同。"
        "一次命中变化就是 11.1 个百分点。此表只描述当前固定验证集。"
        f"主表 Macro-F1 首位的 {leader['method']} 错判为 {leader_wrong or '无'}。",
        markdown_table(("方法","1→3","3→1","3→7","7→3","1→7","7→1"),
                       [(method,*[next(e["count"] for e in errors if e["method"]==method and e["grade"]=="ALL"
                                      and e["true_year"]==a+"Y" and e["predicted_year"]==b+"Y")
                                  for a,b in (("1","3"),("3","1"),("3","7"),("7","3"),("1","7"),("7","1"))])
                        for method in BASELINES]),
        f"五种方法重复评价同一批实物时，最常出现的错向为 {frequent}（{major} 次模型预测）。"
        "这个次数用于描述共同错误，不代表独立样本数。",
        "[模型对比](model_comparison.csv) · [九格召回](class_recall.csv) · [错向全表](misclassification_directions.csv) · [混淆矩阵总图](confusion_matrices/overview.png) · [逐实物预测](predictions_by_sample.csv)",
        "## 哪个模型更稳定",
        "三个 SVM 的同配置复跑均重现逐实物预测与决策分数。随机森林和 DeepMID 则用不同种子检查训练波动。",
        markdown_table(("随机方法","种子 42 / 137 / 2026 命中","相对种子 42 的逐实物一致数","Macro-F1 范围"),
                       [(method," / ".join(str(r["correct"])+"/9" for r in rr),
                         " / ".join(str(r["agreement_count"])+"/9" for r in rr),
                         f'{pct(min(r["macro_f1"] for r in rr))}–{pct(max(r["macro_f1"] for r in rr))}')
                        for method,rr in (("B4",rf_stab),("B5",cnn_stab))]),
        f"随机方法以逐实物预测一致性为主、总命中波动为辅，**{stable_names}**。"
        "只有 9 个验证实物，不同的错判也可能给出相同总命中。三种 SVM 的同配置复现结果一致，"
        "这里的运行稳定性仅适用于当前数据与环境。",
        "[稳定性记录](model_stability.csv) · [额外种子预测](predictions_additional_seeds.csv)",
        "## 全谱与 64 段",
        f"同为线性 SVM，B1 得 {leader_count(primary['B1'])}，B2 得 {leader_count(primary['B2'])}，"
        f"B3（全谱 PCA 5）得 {leader_count(primary['B3'])}。只 B1 判对、只 B2 判对分别为 {b1_only}、{b2_only} 个，"
        f"只 B1 判对、只 B3 判对分别为 {b1_only_pc}、{pc_only} 个。{feature_hint}"
        "S1 中全谱平行对的原始相关中位数为 0.535，允许小幅平移的诊断中位数为 0.751。"
        "小位移可能影响原全谱特征，但本轮同时改变了特征表示，尚未检验实际对齐对年龄预测的影响。",
        "[逐实物配对对照](paired_validation_comparison.csv) · [S1 平行分析](../S1_data_qc/qc_pairs.csv)",
        "## DeepMID 匹配分",
        f"种子 42 的前两名年龄匹配均分差中位数为 {gap:.6f}，**{close}/9** 低于 0.01。"
        f"{caution}0.01 是描述区间，本轮始终输出一条最终年份预测。",
        markdown_table(("茶类","中位前两名差","间距低于 0.01","三实物预测"),gap_lines),
        markdown_table(("种子","9 个验证实物的分差中位数","分差低于 0.01 的实物数"),seed_gaps),
        "每次训练只从同茶类不同训练实物生成正负对。种子 42 的正对候选为银针 7、牡丹 9、寿眉 7。"
        "两条技术平行属于同一实物。训练内小幅增强且只选训练技术视图，验证用等权代表谱。"
        f"本轮使用 TensorFlow {configs['B5_seed42']['versions']['tensorflow']} 的 CPU 环境，"
        "复用项目 build_deepmid 与现有的训练、增强、交换输入及年龄汇总实现。",
        "[候选配对](training_logs/B5_seed42_pair_pool.csv) · [逐参考匹配分](training_logs/B5_seed42_match_scores.csv)",
        "## 下一轮建议",
        f"**{next_step}** {next_detail} 其余改动当前不纳入实验。相关条件作为 C 阶段建议，等待负责人审阅。",
        "[A 阶段数据摘要](DATASET_SUMMARY.md) · [实验台账](experiment_registry.csv) · [各方法配置](model_configs/) · [训练日志](training_logs/)",
    ]
    (OUT/"BASELINE_REPORT.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


def leader_count(rows):
    return f'{sum(r["correct"] for r in rows)}/{len(rows)}'


def main():
    data=read_json(OUT/"data_version.json")
    require(hash_file(OUT/"dataset_manifest.csv")==data["dataset_manifest_sha256"] and
            hash_file(OUT/"development_manifest.csv")==data["development_manifest_sha256"],"Manifest changed during experiments")
    archived=read_json(S1/"execution_verification.json")
    for ref in archived["outputs"]+archived["figures"]:
        f=OUT.parents[2].parent/ref["path"]
        require(hash_file(f)==ref["sha256"],f"S1 artifact changed: {f}")
    runs,configs,registry=load_runs(data)
    write_csv(OUT,"experiment_registry.csv",registry)
    primary,scores,errors,stability=primary_outputs(data,runs,configs)
    plot_confusion(primary)
    report(primary,scores,errors,stability,configs,runs)
    output_names=("DATASET_SUMMARY.md","BASELINE_REPORT.md","model_comparison.csv","predictions_by_sample.csv",
                  "class_recall.csv","misclassification_directions.csv","experiment_registry.csv",
                  "dataset_manifest.csv","development_manifest.csv","model_stability.csv","confusion_matrices/overview.png")
    write_json(OUT/"result_integrity.json",dict(
        model_runs=len(runs),primary_validation_predictions=sum(map(len,primary.values())),historical_test_predictions=0,
        prior_s1_artifacts_unchanged=True,report_script_sha256=hash_file(OUT/"build_report.py"),
        outputs={f:hash_file(OUT/f) for f in output_names},
    ))
    print(f"Report written: {len(runs)} completed runs, 45 primary validation predictions, no historical predictions.",flush=True)


if __name__=="__main__":
    main()
