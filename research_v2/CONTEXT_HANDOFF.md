# DeepMID-TeaAge 上下文交接

更新于 2026-12-06（北京时间）。实验项目位于 D:\项目开发\DeepMID\DeepMID-main。命令工具默认目录可能是上一级，运行前请使用项目根目录。

**当前状态：数据审计、S1、A、B1–B5、C1–C3 均已完成。本轮已停在 C 阶段交付，等待负责人批准下一轮。** 本科生大创以可复现的白茶 ¹H-NMR 年份鉴别与模型对照为目标。银针（YZ）、牡丹（MD）、寿眉（SM）分别进行 1、3、7 年三分类。当前执行口径见本科生修订版方案。 [实验计划](REVISED_EXPERIMENT_PLAN.md) · [验证协议](REVISED_VALIDATION_PROTOCOL.md)

## 数据身份、S1 和 A

- Excel 登记 54 个实物身份，审计 275 条 Bruker 原始实验，跨数据可确认 53 个实物。主 D₂O 清单是 100 条一维 noesygppr1d、52 个实物，独立 DMSO 对照清单是 57 条、35 个实物。含方法比较的文件级口径是 D₂O 106 条、DMSO 68 条。三个数字口径各自保留。 [身份审计](../sample_audit/sample_audit_report.md) · [S1 报告](experiments/S1_data_qc/S1_REPORT.md)
- 主谱含 48 个双谱实物和 4 个单谱实物。固定划分为训练 25 个实物/48 条谱、验证 9 个/17 条、历史留出 18 个/35 条。身份、原始采集哈希、处理谱哈希的集合交集均为零。开发缓存只含前两组的 34 个实物与 65 条技术谱。代表谱由技术谱分别按原流程预处理，再等权平均并按峰值归一。
- 100 条主谱均可形成有效 8192 点输入。37 条有逐谱警报，24 对平行谱有警报，主清单保留全部入组谱。13 条年份冲突继续隔离。YZ_GF_7Y_FD 无可确认实验，SM_DY_1Y_FZ 缺可用的主 D₂O 处理谱，20221024/11 保存了结构可读的原始 FID。20221024 的 26/30 和 20220922 错位以身份冲突报告为准。 [身份冲突](experiments/S1_data_qc/identity_conflicts.md) · [数据质量摘要](experiments/A_B_baseline/DATASET_SUMMARY.md)
- 福州 2022-10-13 与福鼎 2022-10-24 具备基础谱轴可比性，日期、库位和配方共变。技术 QC 警报保留，专业判断仍可待确认。S1 中原计划的嵌套验证在 0/18 个内层训练折满足 DeepMID 所有九格的不同实物正对要求。新版采用已批准的固定 25/9 开发划分。 [采集域](experiments/S1_data_qc/domain_comparability.md) · [分折检查](experiments/S1_data_qc/split_check.json)

冻结凭证见 [data_version.json](experiments/A_B_baseline/data_version.json)。主要 SHA-256 如下。

| A 阶段文件 | SHA-256 |
| --- | --- |
| dataset_manifest.csv | c12b83d73c90e3935a1692d0c46b2edb0abc3deb07a5ed1528fb724db29042e3 |
| development_manifest.csv | ef6cfd015b9dfe18caf425200ead8f5f2d580f77e6c865d2c6e6618d508d3856 |
| development_curves.npz | 643cbdfb27d3a3024261e07d37dea48a59160a8b9a1cd7ec2cf193a5f113f75d |

## B 基准与 C 结果

| 运行 | 固定验证命中 | Macro-F1 |
| --- | --- | --- |
| B1 64 段线性 SVM | 7/9 | 77.5% |
| B2 8192 点线性 SVM | 4/9 | 38.9% |
| B3 五主成分 PCA-SVM | 7/9 | 75.0% |
| B4 64 段 Random Forest，42/137/2026 | 5/9、6/9、6/9 | 55.6%、67.9%、67.9% |
| B5 原 DeepMID，42/137/2026 | 3/9、3/9、5/9 | 26.2%、27.8%、54.8% |
| C1 128 段线性 SVM | 5/9 | 56.7% |

- B4、B5 的两个附加种子均完整。九次 B 运行的配置、日志、导出预测及模型已交叉核验，81 条预测对应同一批 9 个验证实物。 [B 原始报告](experiments/A_B_baseline/BASELINE_REPORT.md) · [多种子复盘](experiments/C_feature_optimization/BASELINE_ANALYSIS.md)
- C1 只改变分段数。B1 的 64 段特征、预测与评分复算吻合。128 段银针预测完全一致，牡丹和寿眉各新增一个 7→3。保留 64 段为主基准和 B3 为传统对照。 [C1 报告](experiments/C_feature_optimization/C1_64_vs_128_REPORT.md) · [对比 CSV](experiments/C_feature_optimization/C_EXPERIMENT_COMPARISON.csv)
- C2 只分析 25 个训练实物。192 条茶类×谱段统计含组内变异、η²、精确置换、BH q 值、相关性及留一稳定性。各茶类最小 q 均高于 0.05。银针第 14 段在 7/8 个训练留一折进入前八，白牡丹第 47 段为 9/9，寿眉第 24 段为 8/8。暂缓特征删减。 [C2 报告](experiments/C_feature_optimization/C2_FEATURE_ANALYSIS.md)
- C3 保留原 DeepMID。仅 Seed 42 全部未预测为 3 年。三个种子真实 3 年分别命中 0/3、0/3、1/3。27 项预测中 24 项第一与第二名分差小于 0.01。原 B 日志无逐步损失，以相同配置回放记录 2700 步，27/27 验证预测一致，逐对分数最大绝对差为零。保留为探索性对照，暂停深度模型改造。 [C3 报告](experiments/C_feature_optimization/C3_DEEPMID_DIAGNOSIS.md)

## 下一步与操作边界

**负责人明确批准后，只开展一次整体谱图对齐对照。** S1 对 48 对技术平行做 ±0.02 ppm 的最佳单移位诊断，Pearson 中位数由 0.535 升到 0.751。这是同对搜索上界，含不同数据用途，仅用以提出假设。冻结一个训练内模板、公共非水区、±0.02 ppm 上限以及插值和边界规则。每条开发谱按同一无标签规则估计位移，对齐后按实物平均，再用原 64 段 SVM。对照为原 B1，固定 25/9、特征和模型参数、Seed 42。先在训练平行谱记录位移和一致性，再一次性比较验证 Macro-F1、三茶类和逐实物变化。每格只有一个验证实物，应按探索性结果解释。 [下一阶段决策](experiments/C_feature_optimization/NEXT_STAGE_DECISION.md)

预设观察银针 YZ_GF_1Y_FZ（B1/C1 的 1→3）、YZ_GF_3Y_FD（B3 的 3→7）和寿眉 SM_DY_3Y_FD（B1/B3/C1 的 3→7）。这三份只用于报告个体变化，位移、参数和窗选择仍由预先协议决定。

任何新实验用独立 experiment_id 和目录，保存配置、输入及代码哈希、逐实物预测与训练日志。保留 QC 警报、难例、所有原谱和历史结果。以 sample_id 为单位，技术平行仅作为同一实物的测量。拟合、筛选和模板构建仅用训练侧。DMSO 独立。历史 18 个实物保持封存，等流程与参数冻结再做最终评价。

## 复现入口

- 核验摘要见 [C_INTEGRITY.json](experiments/C_feature_optimization/C_INTEGRITY.json)。上次交付逐一核验 107 个 C 产物哈希及报告链接，原 B 哈希保持一致。
- 基线入口为 [run_baseline.py](experiments/A_B_baseline/run_baseline.py)，共享谱处理和特征见 [tea_age_cohort.py](../tea_age_cohort.py)。C 阶段入口为 [实验登记](experiments/C_feature_optimization/C_experiment_registry.csv)，其中 C3 训练损失回放和报告用不同脚本。现有结果已完成，后续先读取归档即可。
- 记录的 Git HEAD 为 8231ff8957d95c7e85bcfd100944e3977b2c0585。工作区已有修改及未跟踪成果，当前实验目录也在本地工作区。切换上下文应沿用同一项目路径，以各阶段文件哈希核对实际代码和数据状态。
