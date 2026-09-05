# DeepMID-TeaAge：深度学习辅助白茶 NMR 光谱年份鉴别

> 大学生创新创业训练计划项目《深度学习辅助白茶NMR谱分析及品种识别方法研究》实验代码与文档
> 基于开源框架 [DeepMID](https://github.com/yfWang01/DeepMID)（论文 *Deep Learning-based Mixture Identification for Nuclear Magnetic Resonance Spectroscopy*）复现并迁移

## 项目简介

本仓库将孪生卷积神经网络框架 **DeepMID**（双输入 CNN + 空间金字塔池化 SPP）迁移到**白茶年份鉴别**任务：给定两份白茶 <sup>1</sup>H-NMR 光谱，判断是否来自同一年份（1 年 / 3 年 / 7 年），可用于年份造假筛查。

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

## 关键设计

- **对称锚点增强**：正负样本两侧对称保留"不混合"锚点样本，在低差异区域共同定义决策边界
- **物理盲测隔离**：按年份分层抽样（seed=42），盲测目录通过白名单机制在加载层被排除，杜绝数据泄露
- **on-the-fly 数据管线**：tf.data 生成器实时增强，单 batch 内存约 2MB（对比离线方案 5.2GB OOM）
- **等级隔离**：正样本仅在同年同等级内配对，消除等级化学差异对年份判定的干扰

## 致谢与许可

- 框架与原始代码：[DeepMID](https://github.com/yfWang01/DeepMID)（Yufei Wang et al.），本仓库在其基础上完成环境适配、白茶年份任务迁移、数据增强策略与评估协议的重新设计
- 本仓库代码以 [MIT License](LICENSE) 发布
