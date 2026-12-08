# 负向、持平及诊断性实验

下列命中和 Macro-F1 均采用同一 9 个实物的**固定开发验证**，另标注的训练留一和训练谱诊断使用 25 个开发训练实物。B1 对照为 7/9、77.46%。 [逐运行比较](FINAL_RESULTS_COMPARISON.csv)

| 实验 | 观测 | 在冻结决策中的用途 |
| --- | --- | --- |
| B2 8192 点线性 SVM | 4/9，Macro-F1 38.89% | 保留全谱传统对照；当前划分上 64 段结果更好 |
| B4 64 段 Random Forest | Seed 42/137/2026 为 5/9、6/9、6/9，Macro-F1 55.56%、67.94%、67.94% | 保留不同种子的全部结果 |
| B5 原结构 DeepMID | Seed 42/137/2026 为 3/9、3/9、5/9，Macro-F1 26.19%、27.78%、54.76% | 保留探索性对照。C3 回放复现 27/27 项预测，真实 3 年命中分别为 0/3、0/3、1/3 |
| C1 128 段线性 SVM | 5/9，Macro-F1 56.67%。白牡丹和寿眉各新增一例 7→3 | 冻结 64 段宽度 |
| C2 逐段分析 | 25 个训练实物的各茶类最小 BH q 均大于 0.05 | 第 14、47、24 段保留为观察窗口，分类管线沿用 64 段及训练内常量过滤规则 |
| D1 整体谱图对齐 | 23 对训练平行谱 Pearson 中位数从 0.545 升至 0.771；固定验证 6/9、Macro-F1 67.94%，新增银针 7→3 | 技术重复性与年份预测分别报告，冻结未对齐 B1 |
| E1 原始面积占比、E2 固定对数 | 各 7/9、Macro-F1 77.46%；各 17/25 训练留一。两套逐实物标签均与 B1 一致 | 留作持平对照，沿用 B1 平方根表示 |
| E3 Pareto 缩放 | 6/9、Macro-F1 67.94%；训练留一 3/25、Macro-F1 13.40% | 维持 B1 的 `StandardScaler`，归档 Pareto 分支 |

B3 PCA-SVM 为并行传统对照，固定验证同为 7/9，Macro-F1 75.00%。各对照适用范围限于指定划分和配置，每个茶类 × 年份验证格仅一个实物。 [B 基准及多种子复盘](../C_feature_optimization/BASELINE_ANALYSIS.md) · [C1](../C_feature_optimization/C1_64_vs_128_REPORT.md) · [C2](../C_feature_optimization/C2_FEATURE_ANALYSIS.md) · [C3](../C_feature_optimization/C3_DEEPMID_DIAGNOSIS.md) · [D1](../D1_global_alignment/D1_REPORT.md) · [E 总报告](../E_feature_optimization/E_FINAL_REPORT.md)
