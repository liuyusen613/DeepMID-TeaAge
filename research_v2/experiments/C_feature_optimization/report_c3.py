"""Summarize the archived B5 scores and the separate monitored training replays."""

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from common import AB, OUT, GRADES, NAMES, SEEDS, YEARS, hash_file, read_csv, read_json
from common import require, table, write_csv, write_json, write_md

BASE = OUT / "deepmid_replays"
SCOPES = ("training_reference_pairs", "validation_to_reference")


def iqr(values):
    quartiles = np.quantile(values,[.25,.5,.75])
    return dict(q1=float(quartiles[0]),median=float(quartiles[1]),q3=float(quartiles[2]))


def summary(scores, losses):
    metrics, loss_metrics = [], []
    for seed in SEEDS:
        for grade in GRADES:
            for scope in SCOPES:
                group = [r for r in scores if r["seed"]==seed and r["grade"]==grade and r["scope"]==scope]
                pos = [r["score"] for r in group if r["same_year"]==1]
                neg = [r["score"] for r in group if r["same_year"]==0]
                metrics.append(dict(seed=seed,grade=grade,scope=scope,n_positive=len(pos),n_negative=len(neg),
                    **{f"positive_{k}":v for k,v in iqr(pos).items()},
                    **{f"negative_{k}":v for k,v in iqr(neg).items()},
                    auc=float(roc_auc_score([r["same_year"] for r in group],[r["score"] for r in group]))))
            group = [r for r in losses if r["seed"]==seed and r["grade"]==grade]
            batch = np.array([r["batch_loss_from_tracker"] for r in group])
            require([r["step"] for r in group]==list(range(1,301)), "Incomplete training curve")
            loss_metrics.append(dict(seed=seed,grade=grade,first30_mean=float(batch[:30].mean()),
                last30_mean=float(batch[-30:].mean()),all_batches_mean=float(batch.mean()),
                step300_keras_reported_loss=group[-1]["keras_reported_loss"],
                loss_tracker_count=group[-1]["loss_tracker_count"]))
    return metrics,loss_metrics


def plots(losses, scores, queries):
    fig,axes = plt.subplots(3,3,figsize=(11,8),sharex=True,sharey=True,constrained_layout=True)
    for i,seed in enumerate(SEEDS):
        for j,grade in enumerate(GRADES):
            ax = axes[i,j]
            vals = np.array([r["batch_loss_from_tracker"] for r in losses if r["seed"]==seed and r["grade"]==grade])
            ax.plot(range(1,301),vals,lw=.7,alpha=.28,color="#126879",label="Batch")
            ax.plot(range(20,301),np.convolve(vals,np.ones(20)/20,mode="valid"),lw=1.3,color="#126879",label="20-step mean")
            ax.set_title(f"{grade} | seed {seed}")
            ax.grid(alpha=.2)
            if j==0:
                ax.set_ylabel("Binary cross-entropy")
            if i==2:
                ax.set_xlabel("Optimizer step")
    axes[0,0].legend(fontsize=7)
    fig.suptitle("DeepMID training loss | monitored replay, 300 steps per panel")
    fig.savefig(OUT/"c3_training_loss.png",dpi=170)
    plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(10,4.5),sharey=True,constrained_layout=True)
    for ax,scope in zip(axes,SCOPES,strict=True):
        values = [[r["score"] for r in scores if r["seed"]==seed and r["scope"]==scope and r["same_year"]==same]
                  for seed in SEEDS for same in (1,0)]
        bp = ax.boxplot(values,positions=[.8,1.2,1.8,2.2,2.8,3.2],widths=.3,patch_artist=True,showfliers=True)
        for i,box in enumerate(bp["boxes"]):
            box.set_facecolor(("#3A8991","#D5955A")[i%2])
        ax.set_xticks([1,2,3],SEEDS)
        ax.set(xlabel="Seed",title="Training reference pairs" if scope==SCOPES[0] else "Validation vs. training references")
        ax.grid(axis="y",alpha=.2)
        ax.legend(bp["boxes"][:2],[f"Same year (n={len(values[0])}/seed)",f"Different years (n={len(values[1])}/seed)"],fontsize=7)
    axes[0].set_ylabel("Archived-model match score")
    fig.suptitle("DeepMID same-year and different-year scores | pooled across three tea grades")
    fig.savefig(OUT/"c3_pair_scores.png",dpi=170)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(8,4),constrained_layout=True)
    for i,seed in enumerate(SEEDS):
        group = [r for r in queries if r["seed"]==seed]
        ax.scatter(i+np.linspace(-.17,.17,len(group)), [r["top_gap"] for r in group],
                   c=["#A04A18" if r["true_year"]=="3Y" else "#147D85" for r in group],s=26)
    ax.axhline(.01,ls="--",color="gray",lw=1,label="Descriptive gap marker (0.01)")
    ax.set(xticks=range(3),xticklabels=SEEDS,xlabel="Seed",ylabel="Highest minus second-highest score",
           title="DeepMID archived validation margins | n=9 identities per seed")
    ax.scatter([],[],color="#A04A18",label="True 3-year sample")
    ax.scatter([],[],color="#147D85",label="True 1- or 7-year sample")
    ax.legend(fontsize=8)
    fig.savefig(OUT/"c3_validation_margins.png",dpi=170)
    plt.close(fig)


def main():
    scores, losses, verification, queries, pool_table, replay_predictions = [], [], [], [], [], []
    for seed in SEEDS:
        archived = read_json(AB/"run_results"/f"B5_seed{seed}.json")["predictions"]
        conf = read_json(AB/"model_configs"/f"B5_seed{seed}.json")["grade_models"]
        for r in archived:
            ranked = sorted(YEARS,key=lambda y:r[f"score_{y}"],reverse=True)
            queries.append(dict(experiment_id=f"B5_seed{seed}",seed=seed,**r,
                score_second_year=ranked[1],three_year_advantage=r["score_3Y"]-max(r["score_1Y"],r["score_7Y"])))
        for grade in GRADES:
            path = BASE/f"seed{seed}"
            verification.append(read_json(path/f"{grade}_verification.json"))
            replay_predictions.extend(dict(experiment_id=f"C3_B5_replay_seed{seed}",seed=seed,**r)
                                      for r in read_csv(path/f"{grade}_replay_predictions.csv"))
            losses.extend(dict(seed=seed,grade=grade,step=int(r["step"]),keras_reported_loss=float(r["keras_reported_loss"]),
                batch_loss_from_tracker=float(r["batch_loss_from_tracker"]),loss_tracker_count=float(r["loss_tracker_count"]))
                for r in read_csv(path/f"{grade}_loss.csv"))
            scores.extend(dict(r,seed=seed,same_year=int(r["same_year"]),score=float(r["score"]))
                          for r in read_csv(path/f"{grade}_pair_scores.csv"))
            count_columns = ("same_1Y","same_3Y","same_7Y","cross_1Y_3Y","cross_1Y_7Y","cross_3Y_7Y")
            counts = conf[grade]["same_year_candidate_pairs"]+conf[grade]["different_year_candidate_pairs"]
            pool_table.append(dict(seed=seed,grade=grade,**dict(zip(count_columns,counts,strict=True))))
    require(len(queries)==27 and len(scores)==501 and len(losses)==2700 and len(replay_predictions)==27,"Incomplete C3 exports")
    require(all(hash_file(OUT/r["replay_model"])==r["replay_weights_sha256"] for r in verification),"Changed replay model")
    metrics,loss_metrics = summary(scores,losses)
    write_csv(OUT,"c3_validation_scores.csv",queries)
    write_csv(OUT,"c3_replay_predictions.csv",replay_predictions)
    write_csv(OUT,"c3_archived_model_pair_scores.csv",scores)
    write_csv(OUT,"c3_pair_score_summary.csv",metrics)
    write_csv(OUT,"c3_pair_pool_counts.csv",pool_table)
    write_csv(OUT,"c3_replay_loss.csv",losses)
    write_csv(OUT,"c3_loss_summary.csv",loss_metrics)
    write_csv(OUT,"c3_replay_verification.csv",verification)
    plots(losses,scores,queries)
    audited = []
    for seed in SEEDS:
        r = [p for p in queries if p["seed"]==seed]
        counts = Counter(p["predicted_year"] for p in r)
        audited.append(dict(seed=seed,prediction_counts=[counts[y] for y in YEARS],
                            true_3Y_correct=sum(p["true_year"]=="3Y" and p["correct"] for p in r),
                            n_below_gap_001=sum(p["top_gap"]<.01 for p in r),
                            median_gap=float(np.median([p["top_gap"] for p in r]))))
    write_json(OUT/"c3_summary.json",dict(queries=audited,replay_verification=verification,loss_summary=loss_metrics))
    collapses = [(seed,g,rows[0]["predicted_year"]) for seed in SEEDS for g in GRADES
                for rows in [[r for r in queries if r["seed"]==seed and r["grade"]==g]]
                if len({r["predicted_year"] for r in rows})==1]
    validation_metrics = [r for r in metrics if r["scope"]==SCOPES[1]]
    training_metrics = [r for r in metrics if r["scope"]==SCOPES[0]]
    tr_auc = [r["auc"] for r in training_metrics]
    va_auc = [r["auc"] for r in validation_metrics]
    replay_max = max(r["max_abs_validation_pair_delta"] for r in verification)
    n_agree = sum(r["same_predictions"] for r in verification)
    verdict = ("全部逐对分差在 10⁻⁶ 内，回放可复现原评分。"
               if replay_max<=1e-6 and n_agree==27 else
               "回放与归档存在差异，损失曲线只说明本轮回放过程。归档逐对分数和预测仍用于诊断。")
    sections = ["# C3 DeepMID 诊断",
        "保留 B5 的网络、损失、300 个训练步、数据增强、固定 25/9 划分、按茶类训练和训练参考库。"
        "诊断区分原始归档模型的终点分数和本轮插桩回放记录的损失。技术平行仅供训练过程中抽取同一身份的谱图。",
        "## 正负对数量与匹配分数",
        table(["茶类","同 1 年","同 3 年","同 7 年","1–3 年","1–7 年","3–7 年"],
              ([NAMES[r["grade"]],*(r[k] for k in ("same_1Y","same_3Y","same_7Y","cross_1Y_3Y","cross_1Y_7Y","cross_3Y_7Y"))]
               for r in pool_table if r["seed"]==42)),
        "三个种子的候选池相同。每步从三个同年份子池和三个跨年份子池各抽一对，构成 3 正、3 负。"
        "三个茶类各有三个 3 年训练实物，各贡献三个不同身份的正对。训练参考间的 23 正、69 负与验证对参考的 25 正、50 负分别汇总；多对共享实物。",
        table(["种子","茶类","训练正/负中位","训练 AUC","验证正/负中位","验证 AUC"],
              ([a["seed"],NAMES[a["grade"]],f"{a['positive_median']:.5f} / {a['negative_median']:.5f}",
                f"{a['auc']:.3f}",f"{b['positive_median']:.5f} / {b['negative_median']:.5f}",f"{b['auc']:.3f}"]
               for a,b in zip(training_metrics,validation_metrics,strict=True))),
        f"训练对 AUC 跨茶类和种子为 {min(tr_auc):.3f}–{max(tr_auc):.3f}，验证对 AUC 为 {min(va_auc):.3f}–{max(va_auc):.3f}。"
        "白牡丹训练对的排序分离更明显，Seed 42 的 AUC 从训练对 0.790 降至验证对 0.525。"
        "银针、寿眉验证对的正负中位分数相近。多对共享实物，指标用来描述分布和排序。"
        " [分布图](c3_pair_scores.png)",
        "## 3 年识别与第一、二名分差",
        table(["种子","预测 1/3/7 年数","真实 3 年命中","间隔中位","间隔 <0.01"],
              ([r["seed"],"/".join(map(str,r["prediction_counts"])),f"{r['true_3Y_correct']}/3",
                f"{r['median_gap']:.6f}",f"{r['n_below_gap_001']}/9"] for r in audited)),
        table(["种子","真实 3 年实物","1 年分","3 年分","7 年分","3 年减最强其他年份","预测"],
              ([r["seed"],r["sample_id"],*(f"{r[f'score_{y}']:.6f}" for y in YEARS),
                f"{r['three_year_advantage']:+.6f}",r["predicted_year"]] for r in queries if r["true_year"]=="3Y")),
        "同一茶类三个样品全部判为同一年份的组合为 " +
        ("、".join(f"Seed {seed} {NAMES[g]}→{y}" for seed,g,y in collapses) or "无") + "。",
        "Seed 42 的全部 3 年分数均未成为所在样品的最高分。Seed 137 给出一次 3 年但认错实物，Seed 2026 只有白牡丹的真实 3 年排第一。"
        "模型按参考年份取平均再排序，类均值之间通常只差千分量级，轻微的逐对分数变化足以改变结果。"
        "小参考库与年份平均都可能限制判别，当前证据无法将困难归因于某一训练环节。"
        "0.01 是分差展示标记。所有九个实物逐种子分数与第二名年份见 [明细](c3_validation_scores.csv)，另见 [分差图](c3_validation_margins.png)。",
        "## 三个种子的训练曲线",
        "B 原始日志只有末端命中、AUC 和耗时。C3 在原循环每次调用 train_on_batch 时读取 Keras 已更新的交叉熵累计量，"
        "用相邻总和与计数差还原单步损失。绘图同时给出 20 步滑动均值。读取记录未额外执行训练更新。",
        table(["种子","茶类","前 30 步均值","后 30 步均值","整段均值"],
              ([r["seed"],NAMES[r["grade"]],*(f"{r[k]:.4f}" for k in ("first30_mean","last30_mean","all_batches_mean"))]
               for r in loss_metrics)),
        f"共记录 2,700 步。回放与原归档预测一致 {n_agree}/27，验证逐对分数最大绝对差 {replay_max:.9g}。{verdict}",
        "银针和寿眉的后 30 步均值均在 0.691–0.695 左右，接近批次正负均衡时恒给出 0.5 对应的交叉熵 0.693。"
        "白牡丹的 Seed 42 和 2026 损失下降更明显，验证分别命中 1/3 和 3/3。"
        "训练损失下降程度因茶类、种子而异，尤其需要联合验证对的分离度判断。",
        "配对训练损失与三年份排序是不同指标。结合命中、分差、茶类内集中预测和种子波动，建议 DeepMID 暂保留为探索性对照，优先将精力用于固定特征路线。",
        "相关文件：[损失曲线](c3_training_loss.png)、[逐步损失](c3_replay_loss.csv)、[分数汇总](c3_pair_score_summary.csv)、"
        "[逐对分数](c3_archived_model_pair_scores.csv)、[候选池计数](c3_pair_pool_counts.csv)、"
        "[回放一致性](c3_replay_verification.csv)、[回放配置](deepmid_replays/config.json)。"]
    write_md("C3_DEEPMID_DIAGNOSIS.md",sections)


if __name__ == "__main__":
    main()
