# E1 64 段相对面积与线性 SVM

2026 年 12 月 6 日完成。实验编号 `E1_svm64_relative_area_seed42`。

**E1 与 B1 的固定验证 9 项和训练留一 25 项预测标签逐实物一致。** 固定验证 7/9，Accuracy 77.78%，Macro-F1 77.46%，Balanced Accuracy 77.78%。训练留一 17/25，Macro-F1 68.89%，Balanced Accuracy 68.06%。

将 B1 中的 `sqrt(p)` 改为 64 段面积占比 `p`。使用同一份未对齐 D₂O 代表谱，保留 `VarianceThreshold(0)`、`StandardScaler`、线性 SVC `C=1` 和 Seed 42。三个茶类分别用 8、9、8 个实物拟合，各保留 61 个非常量段。验证预测与分数先保存，再与其他候选统一连接标签评分。 [配置](config.json) · [逐段缩放参数](scaling_parameters.csv) · [训练日志及哈希](training_log.json)

| 茶类 | 固定验证命中 | 训练留一命中 | 固定验证错向 |
| --- | ---: | ---: | --- |
| 白毫银针 | 2/3 | 5/8 | `YZ_GF_1Y_FZ` 为 1→3，7 年仍判对 |
| 白牡丹 | 3/3 | 6/9 | 三项均判对 |
| 寿眉 | 2/3 | 6/8 | `SM_DY_3Y_FD` 为 3→7 |

E1 保住 B1 的正确预测，训练留一指标和两项重点错向数均持平。固定验证 Macro-F1 持平，银针与寿眉的原有错判均持续，因此按预设规则保留 B1 为主基准。决策分数随输入变换而变化，配对结论依据预测标签。 [固定验证逐实物预测与分数](validation_predictions.csv) · [训练留一](loo_predictions.csv) · [预设规则核对](../decision_checks.json)
