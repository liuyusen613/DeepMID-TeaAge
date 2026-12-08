# A 阶段数据质量与冻结摘要

沿用 2022-10-13 和 2022-10-24 的 D₂O noesygppr1d。核验 100 条主谱和 52 个相互独立的登记实物，逐谱检查原机实验号、样品标签、原始 FID、acqus、procs、1r 及关键哈希。100/100 谱均可按项目共享预处理产生有限且有效的 8192 点向量。DMSO 仍为独立数据。

| 子集 | 实物 | 谱 | 本轮角色 |
| --- | ---: | ---: | --- |
| train | 25 | 48 | 拟合 |
| validation | 9 | 17 | 验证 |
| test | 18 | 35 | 只做身份、哈希、文件质量核验 |

| 茶类 / 年份 | 训练实物 | 验证实物 | 历史留出实物 |
| --- | ---: | ---: | ---: |
| YZ / 1Y | 3 | 1 | 2 |
| YZ / 3Y | 3 | 1 | 2 |
| YZ / 7Y | 2 | 1 | 2 |
| MD / 1Y | 3 | 1 | 2 |
| MD / 3Y | 3 | 1 | 2 |
| MD / 7Y | 3 | 1 | 2 |
| SM / 1Y | 2 | 1 | 2 |
| SM / 3Y | 3 | 1 | 2 |
| SM / 7Y | 3 | 1 | 2 |

三对集合之间，实物身份、原始采集及处理谱 SHA-256 的交集均为零。48 个实物各有两条明确平行谱，4 个实物只有一条谱；每条先按既有流程独立预处理，平行谱等权平均后再按峰值归一为一条代表谱。B 阶段文件只含 34 个开发实物、65 条技术谱，历史 18 个身份不进入模型缓存。

保留全部 100 条入组谱，包括 37 条有逐谱警报的谱、24 对有平行警报的实物以及合并标记后 71 条优先复核谱。同一谱的警报可叠加。13 条已有年份冲突继续留在 S1 隔离记录。P36/P38 等平行谱仍按既定规则等权聚合。

逐谱警报计数为 anchor_drift_gt_0.02_ppm 29、baseline_span_rel_peak 4、primary_fwhm_hz 3、phase_lineshape_proxy 1、residual_water_peak_ratio 1、processing_scale_exponent_outlier 1。

当前数据清单 SHA-256 为 `c12b83d73c90e3935a1692d0c46b2edb0abc3deb07a5ed1528fb724db29042e3`。开发清单 SHA-256 为 `ef6cfd015b9dfe18caf425200ead8f5f2d580f77e6c865d2c6e6618d508d3856`。两份清单均含样品 ID、实验编号、原始及处理谱哈希、S1 状态和平行警报。

[当前清单](dataset_manifest.csv) · [开发清单](development_manifest.csv) · [平行警报](flagged_parallel_pairs.csv) · [冻结凭证](data_version.json) · [S1 报告](../S1_data_qc/S1_REPORT.md)
