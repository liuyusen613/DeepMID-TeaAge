# F1 最终候选模型冻结说明

2026 年 12 月 6 日（北京时间）。最终候选为 **B1_seed42，未对齐 64 段平方根相对面积 + StandardScaler + 线性 SVM**。冻结档案保存银针、白牡丹和寿眉三个已拟合分类器，分别预测 1、3、7 年。本阶段直接复制已归档的三个模型文件，逐字节核对 SHA-256。 [最终配置](FINAL_MODEL_CONFIG.json) · [B1 原配置快照](B1_SOURCE_CONFIG.json)

## 冻结流程

| 环节 | 冻结口径 |
| --- | --- |
| 谱图输入 | 现有主 D₂O 清单中的一维 `noesygppr1d` Bruker `pdata/1/1r` 及同实验 `procs`。以 `sample_id` 为单位归并技术平行，沿用已审查的身份及 QC 决策 |
| 逐谱预处理 | 由原 `procs` 重建谱轴，升序插值至 0.5–9.5 ppm 的 8193 点。使用 129 点、第 10 百分位局部基线，扣除后负值置零。丢弃 9.5 ppm 右端点，屏蔽 4.5–5.1 ppm 闭区间。按剩余谱峰归一 |
| 实物代表谱 | 已预处理技术平行等权求均值，再按实物峰值归一。单谱实物按同一规则保留，使用未对齐代表谱 |
| 特征 | 8192 点按升序拆成 64 段，每段 128 点、宽 0.140625 ppm；第 `j` 段为 `[0.5+(j−1)×0.140625, 0.5+j×0.140625)`。每段非负强度和占 64 段强度总和的比例取平方根 |
| 分类流水线 | 各茶类独立拟合 `VarianceThreshold(0)`、`StandardScaler` 和线性 `SVC(C=1, decision_function_shape="ovr", random_state=42)`。原模型均保留 61 个非常量段。决策分数按 1、3、7 年顺序归档 |
| 训练与验证 | 原固定 25 个训练实物（银针 8、白牡丹 9、寿眉 8；48 条谱），及原 9 个开发验证实物（17 条谱）。标准化和分类器的训练人口冻结为原 25 个实物 |

逐段过滤掩膜、训练均值、总体方差与除数，以及线性 SVM 的系数、截距和支持实物身份随参数文件保存。三个 joblib 文件是正式冻结工件，软件版本为 Python 3.13.2、NumPy 2.3.1、SciPy 1.16.1、scikit-learn 1.8.0 和 Joblib 1.5.3。源码实际文件按 SHA-256 与 B1 归档核对并复制，同时保存 Git HEAD `8231ff8957d95c7e85bcfd100944e3977b2c0585`。数据清单、开发清单和数值缓存哈希见配置与数据凭证。 [拟合参数](FINAL_MODEL_PARAMETERS.json) · [数据冻结凭证](FROZEN_DATA_VERSION.json) · [工件校验清单](F_DELIVERY_SHA256.txt)

## 开发验证归档复核

F1 仅加载三个归档模型，对原 9 个开发验证代表谱进行只读复核。9 项预测标签完全一致，各茶类决策分数最大绝对差均为 0。Accuracy 7/9（77.78%）、Macro-F1 77.46%、Balanced Accuracy 77.78%，均属于固定开发验证。另以原训练谱重算过滤掩膜、列均值及方差，与模型内参数一致。 [B1 归档验证预测](B1_DEVELOPMENT_VALIDATION_PREDICTIONS.csv) · [原验证结果快照](B1_DEVELOPMENT_VALIDATION_ARCHIVE.json) · [F2 独立性审查](HOLDOUT_INDEPENDENCE_AUDIT.md)
