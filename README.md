# DeepMID-TeaAge：深度学习辅助白茶 NMR 光谱年份鉴别

> 大学生创新创业训练计划项目《深度学习辅助白茶NMR谱分析及品种识别方法研究》实验代码与文档
> 基于开源框架 [DeepMID](https://github.com/yfWang01/DeepMID)（论文 *Deep Learning-based Mixture Identification for Nuclear Magnetic Resonance Spectroscopy*）复现并迁移

## 项目简介

本仓库将孪生卷积神经网络框架 **DeepMID**（双输入 CNN + 空间金字塔池化 SPP）迁移到**白茶年份鉴别**任务：给定两份白茶 <sup>1</sup>H-NMR 光谱，判断是否来自同一年份（1 年 / 3 年 / 7 年），可用于年份造假筛查。

Windows 用户可在 [GitHub Releases](https://github.com/liuyusen613/DeepMID-TeaAge/releases) 下载 v1.1，完整解压后双击 `Start_DeepMID-TeaAge.cmd`。

```
Input R (32724,1)              Input S (32724,1)
    │                              │
Conv1D(32,5) ×9 + MaxPool       Conv1D(32,5) ×9 + MaxPool   ← 参数共享
    │                              │
    └──→ Concatenate(axis=2) ←────┘
              │
     Conv2D(128, 5×5, stride=2)
              │
     SpatialPyramidPooling([1,2,3,4])  → 3840 维固定输出
              │
     Dense(100, ReLU) + Dropout(0.2)
              │
     Dense(1, Sigmoid) → p ∈ [0,1]
```

## 核心结果

| 实验线 | 任务 | 数据规模 | 关键指标 |
|--------|------|----------|----------|
| 植物风味鉴别（方法验证） | 判断两份 NMR 谱是否同源 | 13 植物 + 16 配方 | val_acc **97.24%**，配方 Top-1 命中 ≥99% |
| 白茶年份鉴别（迁移应用） | 判断两份白茶谱是否同年 | 156 光谱 / 3 年份 | 跨年鉴别 **83.1%**（1Y vs 7Y **90%**），同年确认 **38.5%**（银针 75%） |

白茶年份实验经过 **4 版迭代（v1.0→v3.0）**：定位训练–测试分布裂隙根因后，提出**对称锚点数据增强策略**（正样本 20% + 负样本 30% 不混合锚点），同年确认能力提升 5 倍。详细分析见[实验报告](实验报告.md)与[白茶年份鉴别阶段报告](白茶年份鉴别阶段报告.md)。

| 版本 | 增强策略 | 跨年鉴别 | 同年确认（跨样本） |
|:----:|----------|:---:|:---:|
| v1.0 | 原始基线（正样本全部混合增强） | 97% | 7.7% |
| v2.0 | 20% no-mix 正锚点 | 41.5% | 86.5% |
| v2.1 | no-mix 降至 10% | 86.2% | 25% |
| **v3.0** | **对称锚点（正 20% + 负 30%）** | **83.1%** | **38.5%** |

![v3.0 训练曲线](result/tea_age/v3.0/tea_age_loss_acc.png)

## 仓库结构

```
DeepMID-TeaAge/
├── DeepMID.py              # 植物风味鉴别模型（框架复现，训练/预测/评估）
├── augment.py              # 离线数据增强（风味实验线）
├── DeepMID_TeaAge.py       # 白茶年份鉴别 v3.0（on-the-fly 增强 + 物理盲测隔离）
├── DeepMID_TeaAge_DMSO.py  # DMSO 溶剂对照实验
├── readBruker.py           # Bruker 格式 NMR 数据读取
├── airPLS.py               # airPLS 基线校正算法
├── model/                  # 训练好的模型权重（.h5）与盲测划分记录
├── result/                 # 训练曲线、盲测报告、混淆矩阵
├── 实验报告.md              # 两实验线完整技术报告
├── 白茶年份鉴别阶段报告.md   # v1.0→v3.0 迭代与物理上限分析
├── 实验日志.md              # 逐步操作记录（环境、bug、版本演进）
└── Project_Handbook_v2.txt # 实战避坑手册（环境/参数/数据管理）
```

## 环境配置

```
Python 3.8 + TensorFlow 2.5（GPU）+ CUDA 11.0 / cuDNN 8.1
```

```shell
conda create --name pSCNN python=3.8.13
conda activate pSCNN
pip install -r requirements.txt
pip install tqdm
```

> 硬件说明：全部实验在 RTX 3050 Ti（4GB 显存）上完成。代码内置 `set_memory_growth` 动态显存分配，batch=8 为该显存下的实测上限。

## 复现步骤

```shell
# 白茶年份鉴别（v3.0 对称锚点策略）
python DeepMID_TeaAge.py      # bTrain=True 训练；bTrain=False 加载权重做盲测

# 植物风味鉴别
python DeepMID.py
```

**数据说明**：NMR 原始数据（Bruker 格式，D2O/DMSO 两组）不随仓库发布，请将数据放入 `data_processed/D2O_FLAT/` 等目录后运行；数据划分记录见 [model/tea_age/holdout_dirs.json](model/tea_age/holdout_dirs.json)（seed=42 可复现）。

## 双路线白茶年份实验

输入已知茶类的 D₂O 一维 ¹H NMR 谱，输出该茶类的 1 年、3 年、7 年平均匹配分和最高分对应的年份。路线 A 调用[现有网页](deliverables/tea_age_web/index.html)的 64 谱区逻辑回归训练和预测代码。路线 B 使用 `DeepMID_TeaAge.py` 中的双输入 CNN + SPP，输入为 8192 点的谱图序列。

### 首轮运行

需要项目 Miniconda `pSCNN` 环境和 PATH 上的 Node.js。在 `DeepMID-main` 中运行以下命令，每次训练和评估使用新的输出目录。以下命令使用 CPU，与首轮实验一致。建议使用生成权重时的 TensorFlow 环境加载权重。

```powershell
conda activate pSCNN
python tea_age_dual.py --cpu fit --out result/tea_age_dual_repeat/models
python tea_age_dual.py --cpu evaluate --bundle result/tea_age_dual_repeat/models --out result/tea_age_dual_repeat/holdout --historical-web
python tea_age_dual.py --cpu predict --bundle result/tea_age_dual_repeat/models --grade YZ --spectra your-spectrum.csv
```

默认从本地 `deliverables/tea_age_web_samples/` 的网站样本索引读取登记年份和实物茶样编号。该目录的数据由研究项目保管。使用自己的数据训练或评估时，请传入下文所述的 `--manifest`。已有的 18 份留出茶样用于首轮探索比较。按种子 42 从其余 34 份中每个茶类和年份各抽 1 份做验证，余下 25 份是两条路线共同的训练茶样和参考库。两条路线读取相同的代表谱，统一使用 0.5–9.5 ppm、局部分位数基线和 4.5–5.1 ppm 水峰屏蔽。每步给 DeepMID 三组同年对及三组跨年对，各组合抽一对不同实物茶样，位移和噪声增强仅用于训练。验证茶样逐份对照训练参考库。每个茶类在第 100、300 和 600 步分别验证，依次按验证年份命中数最高、三种年份组合的平均匹配 ROC AUC 最高、步数最早选定权重。

- `models/development_samples.csv` 记录训练和验证样品编号，`models/bundle.json` 记录参考样品和选定步数。
- `models/validation_pairs.csv` 给出 1/3、3/7、1/7 三种组合的正负样本命中数和 ROC AUC。
- `models/YZ.web.json` 等模型可导入现有网页。DeepMID 的 `.weights.h5`、`.references.npy` 和 `bundle.json` 随模型目录一起保留。
- `holdout/predictions.csv` 给出逐样品登记年份、两条路线的预测和各自的三个平均匹配分。`summary.csv` 给出总计及各茶类准确率、1→3 和 3→1 次数，`confusion.csv` 给出完整的年份混淆矩阵。
- `--historical-web` 额外导出网页原有自动预设在这 18 份样品上的重放结果，以及历史记录 15/18。

首轮同题比较中，网页路线判对 11/18，DeepMID 判对 9/18。1→3 从 3 次降到 1 次，3→1 从 2 次升到 3 次。这批样品的 1↔3 错判合计少 1 次，总命中少 2 份。原网页预设重放为 15/18，使用的是原有参考库和模型。可查看[逐样品结果](result/tea_age_dual_round1/holdout/predictions.csv)、[准确率汇总](result/tea_age_dual_round1/holdout/summary.csv)和[年份混淆矩阵](result/tea_age_dual_round1/holdout/confusion.csv)。

### 新样品和独立验证

`predict` 接受茶类代码 `YZ`、`MD`、`SM` 或中文名，并可用 `--out` 保存 JSON。`--spectra` 可接收同一份茶样的多条重复测量。每条 CSV 为 `ppm,intensity` 两列，覆盖 0.5–9.5 ppm。程序先逐条预处理再平均，每份实物茶样在参考库中占一项。CSV 的 D₂O 和 ¹H 条件由采集记录确认。

自定义实验清单采用 UTF-8 CSV，列名为 `sample_id,grade,year,split,path`。`year` 填 `1Y`、`3Y` 或 `7Y`，`split` 填 `train`、`validation` 或 `test`，相对路径以清单目录为基准。同一份茶样的重复谱使用同一 `sample_id` 和同一分组。每个茶类的每个年份至少填两份训练茶样及一份验证茶样。用 `fit --manifest` 训练自定义清单。参数固定后，另建一份 `split` 均为 `test` 的独立样品清单，用 `evaluate --manifest` 和已保存的模型目录运行评估。

## 关键设计

- **对称锚点增强**：正负样本两侧对称保留"不混合"锚点样本，在低差异区域共同定义决策边界
- **物理盲测隔离**：按年份分层抽样（seed=42），盲测目录通过白名单机制在加载层被排除，杜绝数据泄露
- **on-the-fly 数据管线**：tf.data 生成器实时增强，单 batch 内存约 2MB（对比离线方案 5.2GB OOM）
- **等级隔离**：正样本仅在同年同等级内配对，消除等级化学差异对年份判定的干扰

## 致谢与许可

- 框架与原始代码：[DeepMID](https://github.com/yfWang01/DeepMID)（Yufei Wang et al.），本仓库在其基础上完成环境适配、白茶年份任务迁移、数据增强策略与评估协议的重新设计
- 本仓库代码以 [MIT License](LICENSE) 发布
