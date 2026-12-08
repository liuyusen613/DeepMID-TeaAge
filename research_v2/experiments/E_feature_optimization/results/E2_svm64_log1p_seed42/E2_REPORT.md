# E2 64 段固定对数变换与线性 SVM

2026 年 12 月 6 日完成。实验编号 `E2_svm64_log1p_seed42`。

**E2 与 B1 的固定验证 9 项和训练留一 25 项预测标签逐实物一致。** 固定验证 7/9，Accuracy 77.78%，Macro-F1 77.46%，Balanced Accuracy 77.78%。训练留一 17/25，Macro-F1 68.89%，Balanced Accuracy 68.06%。

仅将 B1 中的 `sqrt(p)` 改为 `log1p(64 × p)`，系数 64 由预先固定的段数给出。沿用未对齐 D₂O 代表谱和原 `VarianceThreshold(0)`、`StandardScaler`、线性 SVC `C=1` 与 Seed 42。三个茶类各保留 61 个非常量段。验证预测与分数在统一评分前冻结。 [配置](config.json) · [逐段缩放参数](scaling_parameters.csv) · [训练日志及哈希](training_log.json)

| 茶类 | 固定验证命中 | 训练留一命中 | 固定验证错向 |
| --- | ---: | ---: | --- |
| 白毫银针 | 2/3 | 5/8 | `YZ_GF_1Y_FZ` 为 1→3，7 年仍判对 |
| 白牡丹 | 3/3 | 6/9 | 三项均判对 |
| 寿眉 | 2/3 | 6/8 | `SM_DY_3Y_FD` 为 3→7 |

E2 保住 B1 的正确预测，训练留一指标和两项重点错向数均持平。固定验证 Macro-F1 持平，银针与寿眉的原有错判均持续，因此按预设规则保留 B1 为主基准。 [固定验证逐实物预测与分数](validation_predictions.csv) · [训练留一](loo_predictions.csv) · [预设规则核对](../decision_checks.json)
