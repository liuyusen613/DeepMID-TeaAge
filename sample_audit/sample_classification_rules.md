# DeepMID-TeaAge 样品分类规则

## 身份与来源

以《白茶样品信息-黄彪0608.xlsx》Sheet1 的 A3:B38 和 E3:F20 编号清单为准。6 月 2 日送样为大延和天湖，5 月 25 日寄样为广福。通过原始中文目录和同号 Bruker 标题的对应关系确认 GF = 广福、DY = 大延、TH = 天湖，以及 FD = 福鼎库、FZ = 福州库。原始目录与标题对应关系可在 sample_identity_mapping.csv 按品牌筛选。

sample_id 使用 `茶类_品牌_年份Y_库位`，例如 `MD_TH_3Y_FD`。这个键兼容现有项目的实物标识，在本登记表内与批次和序号一一对应。脚本遇到重复的登记键会停止，新增批次若含同键实物，须先引入批次或登记号来区分。实物的两次平行测量、复测和不同溶剂或序列都共用实物身份。登记表有 54 个实物身份和 108 个登记平行位次。

## 原始命名解析

解析仅规范化副本字符串。统一大小写、全半角、常用连字符、空格和下划线，再匹配完整模板。仅可剥离形如「实验编号 - 采集程序 - 」的前缀。年份只取模板内独立年龄捕获位，允许 1、3、7。平行号只取模板的独立末位或固定语义位，允许 1、2。日期来自实验日目录，实验编号来自实验目录前缀并与 acqus 内原机路径核验。

| 规则 | 实例 | 捕获项 |
| --- | --- | --- |
| compact_age_site_solvent | YZGF1-FZ-dmso、MDTH1-FD-dmso-2 | 茶类、品牌、年龄、库位、溶剂、可选平行号 |
| site_age_replicate | SMGF-FZ-7-1、MDTH-FD-3-2 | 茶类、品牌、库位、年龄、平行号 |
| compact_age_method | YZGF3 DMSO HSQC | 茶类、品牌、年龄、溶剂。库位和平行号可由同一实验的独立来源提供 |
| age_replicate_site_solvent | YZGF-1-2 FD D2O noesy1d | 茶类、品牌、年龄、平行号、库位、溶剂 |
| age_replicate_solvent_method | YZGF-1-1 D2O FD noesy1d、MDDY-1-2 DMSO noesy1d | 茶类、品牌、年龄、平行号、溶剂、可选库位 |
| chinese_acquisition | 1 - noesy1d - 银针广福 1 年 - 福州 - dmso | 茶类、品牌、年龄、库位、溶剂、可选平行号 |

原始中文目录、对应的 pdata 标题和可定位的 Word 截图逐条保留。Word 截图源位置写入 docx_source。会影响冲突判断或补齐本地缺失标签的截图文字另行转录。精确匹配登记键后，标签来源保留表名和单元格。身份字段有冲突时保留各候选，冲突字段留空；时间顺序、上下邻号和谱图结果都不用于猜测。2022-09-04 批次标题缺平行号，保留空值。Excel E32 的示例图对应 2022-09-22 的天湖牡丹记录，E33 用于溶剂回退判断。

## 元数据字段

| 字段 | 含义 |
| --- | --- |
| sample_id | 唯一登记实物身份。无法确认时为空 |
| tea_type、age_year | YZ 白毫银针、MD 白牡丹、SM 寿眉。年份为 1、3、7 或空 |
| storage_location、brand、shipment_batch | 库位、品牌、Sheet1 批次 |
| solvent、solvent_raw | 归一化溶剂及仪器原字符串 |
| pulse_sequence、experiment_type、nucleus | 采集程序、实验类型和观测核 |
| replicate_id、experiment_date、experiment_id | 平行号、实验日、日期与实验号组合 |
| spectrum_path、raw_path、processed_path | 可用文件定位、采集文件、发现的处理文件。总表路径相对工作区根目录，清单 path 相对清单文件 |
| label_source、parse_evidence、solvent_evidence | 登记单元格、逐来源规则与候选、溶剂判定依据 |
| parse_status、confidence | identified 表示身份与登记表匹配。独立字段来源一致为 HIGH，单一身份标签加登记匹配为 MEDIUM。冲突不能确定身份为 LOW。早期实验为 NOT_APPLICABLE |
| qc_status、valid_1h、dataset、split | 文件质量状态、一维氢谱有效标志、队列归属及固定划分 |

## 溶剂、序列和日期

- 使用 acqus 的 SOLVENT 并核对标题、原始目录中的显式 DMSO / D2O / 重水。两者冲突时为 UNKNOWN。D2O_salt、H2O+D2O_salt 归到含 D2O 的体系，原始配方字段保留；有证据时可做分层分析。缺少溶剂字段及显式证据时，仅按 Excel E33 将 noesygppr1d 回退为 D2O。
- 实际采集程序以 acqus 的 PULPROG 为准。目录的 noesyppr1d 有时是 noesygppr1d 或 noesypr1d 的手写形式，分别保存。1D NOESY、zg30、zgpr、13C、DEPT135、HSQC、COSY、二维 NOESY、两套 HMBC 和两套 TOCSY 按原始序列区分。2023-04-10 其中四条 D2O 标题写 noesy1d，仪器记录是 noesygppr1d，保留差异并归入方法比较。
- 2022-07-01 和 2022-07-08 为标准品、提取条件及方法筛选。2022-09-04、09-18、09-22 和 09-29 为 DMSO 候选。2022-10-13、10-24 为 D2O 主研究候选。2023-04-10 按方法和样品逐条登记，独立保留。同一天出现的不同序列依实际程序分类。

## 有效谱、别名和划分

有效一维氢谱要求身份确定、溶剂确定、仪器记录为一维 ¹H、pdata/1 中有可解码的 1r 与配套 procs、ppm 覆盖 0.5–9.5，信号有限、非常量且经基线与溶剂区间屏蔽后有正信号。缺 FID 但处理谱通过检查时标为 processed_only。缺 procs 的记录不借用同批其他实验或 991/992 处理目录的参数。后者多为积分和峰表的次级处理号，全部可在文件索引追踪。此口径是文件质量检查，峰校准、相位和信噪比仍可逐谱复核。

同一原始实验按日期及实验号计一次，文件哈希用于识别 FLAT、旧样品库和原生留出副本。文件层保留每个副本和处理目录。网站 CSV 的来源字段为代表谱的来源定位，网站导出可合并同一身份的多条谱。内容相同的信号不能跨子集。相同身份、相同溶剂、相同序列、相同平行号而哈希不同的记录标作重复测量，仍计同一个实物身份。

- d2o_primary_manifest.csv 只收 2022-10-13 和 2022-10-24 的 noesygppr1d。
- dmso_comparison_manifest.csv 只收 2022 年 9 月候选日期的 noesy1d。其余已确认的溶剂或序列保留在总表的方法比较记录中。
- 两份清单共用 sample_register.csv 的划分。按茶类与年份保留网站历史测试身份，必要时补足两个有效主 D2O 测试身份。每格再用固定种子 42 的身份哈希顺序选择一个主 D2O 验证身份，其余分到训练。测试结果不能用于选择参数。历史测试身份已在多个实验用过，见 data_leakage_check.md。

## 重建与项目接口

在 DeepMID-main 执行 `python audit_tea_age_samples.py` 重新读取来源并生成 CSV 和审计报告。可用 `--out` 指定另一目录。需要项目 Python 环境的 numpy、scipy 和 openpyxl。复核表包含身份冲突、溶剂冲突、缺失处理谱、缺平行号和方法标签差异。所有 CSV 使用带 BOM 的 UTF-8。

64 段特征与 DeepMID 卷积路线共用 tea_age_cohort.load_samples 读取 d2o_primary_manifest.csv。现有双路线入口的 `--manifest` 可显式选用新清单，原来的 CSV 加载和默认入口继续使用既有索引。原生 1r 经相同的 ppm 网格、基线、掩膜和峰值归一化，随后按实物分组处理平行谱。DMSO 对照的溶剂峰掩膜不同，留作独立对照。
