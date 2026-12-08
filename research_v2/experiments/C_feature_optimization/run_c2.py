"""Training-only feature effects, correlation and leave-one-identity-out stability."""

from itertools import combinations
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn

from common import AB, OUT, GRADES, NAMES, YEARS, load_development, require, table, trace_config
from common import write_csv, write_json, write_md
from run_baseline import model_for
from tea_age_cohort import web_feature

RUN = "C2_train_only_feature_analysis"
TOP = 8
CORR = .90


def permutations(labels):
    indexes = set(range(len(labels)))
    for one in combinations(sorted(indexes), labels.count("1Y")):
        rest = indexes.difference(one)
        for three in combinations(sorted(rest), labels.count("3Y")):
            yield [0 if i in one else 1 if i in three else 2 for i in range(len(labels))]


def effect_analysis(x, labels):
    centered = x - x.mean(axis=0)
    total = np.square(centered).sum(axis=0)
    sizes = np.array([labels.count(y) for y in YEARS])
    observed = np.array([YEARS.index(y) for y in labels])
    assignments = np.array(list(permutations(labels)))
    require(sum(np.all(assignments==observed,axis=1)) == 1, "Observed allocation missing")
    group_ss = np.zeros((len(assignments),x.shape[1]))
    observed_ss = np.zeros(x.shape[1])
    for i,size in enumerate(sizes):
        observed_ss += np.square(centered[observed==i].sum(axis=0))/size
        group_ss += np.square((assignments==i).astype(float) @ centered)/size
    variable = np.ptp(x,axis=0) > 0
    eta_square = np.divide(observed_ss,total,out=np.zeros_like(total),where=variable)
    p = (group_ss >= observed_ss-1e-12*total).mean(axis=0)
    p[~variable] = 1
    order = np.argsort(p,kind="stable")
    q = np.zeros_like(p)
    q[order] = np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return eta_square,p,q,len(assignments)


def importance(x, labels):
    pipeline = model_for("B1",42).fit(x,labels)
    mask = pipeline.named_steps["variance"].get_support()
    out = np.zeros(x.shape[1])
    out[mask] = np.sqrt(np.mean(np.square(pipeline.named_steps["svc"].coef_),axis=0))
    return out


def top_indexes(a):
    return np.argsort(-a,kind="stable")[:TOP]


def main():
    data,samples,reps,_ = load_development()
    training = [s for s in samples if s.split=="train"]
    require(len(training)==25 and set(s.sample_id for s in training)==set(data["fixed_membership"]["train"]),
            "Unexpected Feature Analysis cohort")
    effects,correlations,folds,overview = [],[],[],[]
    fig, axes = plt.subplots(3,1,figsize=(10,8),sharex=True, constrained_layout=True)
    for ax,grade in zip(axes,GRADES,strict=True):
        subjects = [s for s in training if s.grade==grade]
        labels = [s.year for s in subjects]
        classes = np.array(labels)
        x = np.array([web_feature(reps[s.sample_id]) for s in subjects])
        eta,p,q,n_perm = effect_analysis(x,labels)
        coefficients = importance(x,classes)
        counts = np.zeros(64,dtype=int)
        for i,s in enumerate(subjects):
            keep = np.arange(len(subjects)) != i
            scores = importance(x[keep],classes[keep])
            top = top_indexes(scores)
            counts[top] += 1
            folds.extend(dict(grade=grade,left_out_training_sample_id=s.sample_id,segment=b+1,
                              coefficient_rms_standardized=float(value),in_top_8=int(b in top))
                         for b,value in enumerate(scores))
        nonconstant = np.flatnonzero(np.ptp(x,axis=0)>0)
        matrix = np.corrcoef(x[:,nonconstant],rowvar=False)
        partners = {j:0 for j in range(64)}
        high = 0
        for i,j in combinations(range(len(nonconstant)),2):
            a,b = int(nonconstant[i]),int(nonconstant[j])
            r = float(matrix[i,j])
            flagged = abs(r) >= CORR
            if flagged:
                partners[a] += 1
                partners[b] += 1
                high += 1
            correlations.append(dict(grade=grade,segment_a=a+1,segment_b=b+1,
                                     pearson_r=r,abs_r_ge_0_90=int(flagged)))
        for j in range(64):
            effects.append(dict(experiment_id=RUN,grade=grade,segment=j+1,ppm_low=.5+j*(9/64),
                            ppm_high=.5+(j+1)*(9/64),n=len(x),n_exact_allocations=n_perm,
                            feature_mean=float(x[:,j].mean()),feature_sd=float(x[:,j].std(ddof=1)),
                            eta_squared=float(eta[j]),permutation_p=float(p[j]),bh_q=float(q[j]),
                            coefficient_rms_standardized=float(coefficients[j]),
                            loo_top8_count=int(counts[j]),loo_top8_fraction=counts[j]/len(x),
                            high_abs_r_partners=partners[j],
                            **{f"{y}_n":labels.count(y) for y in YEARS},
                            **{f"{y}_mean":float(x[classes==y,j].mean()) for y in YEARS},
                            **{f"{y}_sd":float(x[classes==y,j].std(ddof=1)) for y in YEARS}))
        overview.append(dict(grade=grade,n=len(x),n1=labels.count("1Y"),n3=labels.count("3Y"),
                             n7=labels.count("7Y"),allocations=n_perm,eligible_correlations=len(nonconstant)*(len(nonconstant)-1)//2,
                             high_correlations=high,min_q=float(q.min()),bh_below_05=int(sum(q<=.05)),
                             eta_top=[int(i+1) for i in top_indexes(eta)[:3]],
                             stability_top=[int(i+1) for i in np.lexsort((-coefficients,-counts))[:3]]))
        xppm = .5+(np.arange(64)+.5)*(9/64)
        ax.bar(xppm,counts/len(x),width=.12,color="#147D85",alpha=.8,label="Top-8 frequency")
        ax.plot(xppm,eta,color="#A24B14",label="Year association (eta-squared)",linewidth=1.3)
        ax.set(title=f"{grade} | n={len(x)} independent training samples",ylim=(0,1.05),ylabel="Fraction")
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(loc="upper right",fontsize=8)
    axes[-1].set(xlabel="Segment centre (ppm)",xlim=(.5,9.5))
    fig.suptitle("64-segment features | training-only association and stability")
    fig.savefig(OUT/"c2_feature_stability.png",dpi=170)
    plt.close(fig)
    write_csv(OUT,"c2_feature_effects.csv",effects)
    write_csv(OUT,"c2_feature_correlations.csv",correlations)
    write_csv(OUT,"c2_stability_folds.csv",folds)
    write_json(OUT/"c2_summary.json",overview)
    write_json(OUT/"c2_config.json",trace_config(RUN,data,[OUT/"run_c2.py",OUT/"common.py",AB/"run_baseline.py"],
        dict(uses_validation=False,python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
             segments=64,association="categorical eta squared, exact unconditional label permutation conditional on class counts",
             p_adjustment="Benjamini-Hochberg across 64 segments per tea grade, exploratory",
             redundancy_abs_pearson_threshold=CORR,stability="StandardScaler+linear SVC OVO coefficients, deterministic LOIO",
             top_k=TOP,seed=42)))
    by_segment = {(r["grade"],r["segment"]):r for r in effects}
    sections = [
        "# C2 64 段特征贡献分析",
        "只分析固定的 25 个训练实物。特征是每段相对积分的平方根，使用与 B1 一致的平均代表谱。"
        "每段按茶类和年份计算均值、样本标准差。年份按三组类别处理，以组间方差比例 η² 衡量与年份标签的关联。",
        "在每个茶类内枚举保持各年份样本数的所有标签分配，计算右尾置换 p 值，按 64 段进行 BH 调整。"
        "置换未做库位、品牌或批次分层，加上相关谱段、极小样本和采集域混杂，p 与 q 仅作探索性排序。"
        "这些 ppm 窗口尚未做化合物归属。 [BH 原始论文](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)",
        "相关性在每个茶类的训练实物中计算。将 |r| ≥ 0.90 的谱段对标为可能冗余。"
        "稳定性采用训练集逐个实物留一复算，每折重新拟合常量过滤、标准化和 B1 线性 SVM。"
        "每段以三个成对线性分类器的标准化空间系数均方根排序，统计进入前八的次数。"
        "并列按段号处理。未用验证集筛段，也未训练任何删段版本。",
        "## 每茶类概况",
        table(["茶类","训练实物","1/3/7 年","标签分配数","高相关段对","最小 q","q ≤ .05"],
              ([NAMES[r["grade"]],r["n"],f"{r['n1']}/{r['n3']}/{r['n7']}",r["allocations"],
                f"{r['high_correlations']}/{r['eligible_correlations']}",f"{r['min_q']:.3f}",r["bh_below_05"]] for r in overview)),
        "## 候选 ppm 区域",
        table(["茶类","入表依据","段号","ppm 窗口","1/3/7 年均值","η²","q","留一前八","高相关邻段数"],
             ([NAMES[g],k,j,f"{r['ppm_low']:.4f}–{r['ppm_high']:.4f}",
               "/".join(f"{r[f'{y}_mean']:.4f}" for y in YEARS),f"{r['eta_squared']:.3f}",f"{r['bh_q']:.3f}",
               f"{r['loo_top8_count']}/{r['n']}",r["high_abs_r_partners"]]
              for summary in overview for g in [summary["grade"]]
              for k, which in (("η² 前三","eta_top"),("留一稳定性前三","stability_top"))
              for j in summary[which] for r in [by_segment[g,j]])),
        "跨折反复出现的区段可供后续对照，但整谱归一化和相关谱段会改变线性系数。"
        "保留各茶类的候选差异，当前证据不足以据此设置全茶类通用筛选规则。",
        "产物：[逐段统计、年份均值和标准差](c2_feature_effects.csv)、[相关矩阵长表](c2_feature_correlations.csv)、"
        "[留一折系数](c2_stability_folds.csv)、[稳定性图](c2_feature_stability.png)、[配置](c2_config.json)。"]
    write_md("C2_FEATURE_ANALYSIS.md",sections)
    print(overview,flush=True)


if __name__ == "__main__":
    main()
