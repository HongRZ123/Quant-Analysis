# A 股板块轮动综合扫描｜分析工作记录

## 原始记录导航

- [分析讨论](分析讨论.md)：原始问题、分析范围、授权、方法纠偏和看过结果后的追加要求，保留相关对话原文。
- [开始前的设计、实跑与补核](baseline/设计与执行记录.md)：Work 的原始方案、修改指令、当时的发现和补核回复。对应的原日志：[日频](baseline/reproduction.log)、[分钟](baseline/minute_replay.log)。
- [长历史扩展执行记录](expanded/扩展执行记录.md)：扩展要求、原始进展和交付。对应的原日志：[长历史及层级复跑](expanded/expanded-replay.log)。 
- [长历史证据索引](expanded/Evidence.html)和[成果目录](../../output/analysis-26-1123-1/README.md)可交叉查阅。[近段图谱](baseline/atlas.html)及[旧交付存档](expanded/reference/)留在工作目录。以下是事后整理的导航性说明，用于对照问题、代码和结果；过程原件在上面。


## 1. 原始分析输入

博士的出发点（节录自 2026-11-23 至 24 日的量化讨论）：

> 板块之间的关系和板块自身的性质都很重要，但是前者远重要于后者，后者的重要性在于，会关键地影响到比较过程中对于不同指数的处理方式，毕竟均值和波动性完全不一样，而且同样的指数变化可能对不同指数而言意义完全不同，而且更加关键的是，成交量在这里和指数自身也有很大的关系。

> 我的想法不是先做一次关键点探测，因为那是工程角度的思路。我的想法是做一次扫描。……我希望能够把这些能够做的检测都做一遍，然后再深度研究这些分析结果，从中找到规律，而不是先验的确定关键点。

> 你也不应该死规定用哪些工具，譬如 GARCH 模型你现在肯定没有想到，但是也许就用的到。

> 在这第一次分析中，广度和分析的相互结合度大于深度。最终我需要看到一份完整的 output，包含丰富的分析成果，包括可视化内容。

看过初稿后的追加要求：已有分析过度集中在最显眼的部分；这一次分析应当全盘扫描、尽量放大时间跨度，用足够的统计构造区分现象。允许使用已有分钟数据和可用计算资源；控制重复计算的成本，保留有解释力的覆盖。费用／执行约束与分析范围分开处理。

整个分析的问题是：**市场共同涨跌、行业之间的联动或接替，以及行业自身的价格和成交变化，历史上如何共同发生；这些关系在什么尺度、阶段与行业层级才会显现？**

## 2. 从问题到实际计算

| 问题 | 采用的构造与选择理由 | 稳定执行代码 · 关键证据 |
| --- | --- | --- |
| 最长能比到何时？ | 枚举两份日线源的代码、版本、覆盖与共同日期；用交叉数据核对收盘和量额，按 2003／2014／2021 分类分别建面板。段首和切换处不跨版算收益；同名同码需有历史对应证据。六个粗粒度经济组用于跨版可比性复核。 | [长样本计算](expanded/history_scan.py)、[来源对账](expanded/overview.py) · [版本和匹配审计](expanded/evidence/source_and_matching_audit.json)、[代码身份](expanded/evidence/pc_index_identity.csv) |
| 板块相似是大盘带动，还是板块之间本来就有关联？ | 在同一组交易日上比较原始收益和剥离市场成分的残差。长历史用申万 A 作为共同参照，滚动回归窗口为 120 日、至少 90 日，回归参数滞后一日；近期另用多个宽基及剔除双方的其余行业等权参照。看全量逐对分布、市场状态、上下尾和成块重抽样；核对统一极端日与匹配窗口。 | [长样本日线](expanded/history_scan.py)、[近期逐对](baseline/pair_checks.py) · [跨期总表](expanded/evidence/l1_cross_period_summary.csv)、[尾部](expanded/evidence/long_directional_tail.csv)、[重抽样](expanded/evidence/long_bootstrap.csv) |
| 排名换位是否真是轮动？谁先、谁后？ | 先把共振、相对收益排名换位、双方反向转折拆开。用非重叠日／五交易日窗口与固定或按过去数据形成的群组，看旧组和新组能否同时跨过相对强弱界线，再对读成交份额；保留实际基率、能保存序列结构的分段错位参照及反例。另扫 1／5／21 日的方向关系，控制目标行业自身走势，避免把同涨同跌读成先后传递。 | [长历史群组](expanded/long_handoff.py)、[换位定义与对照](baseline/group_transition.py)、[时序](baseline/temporal.py) · [群组形成](expanded/evidence/group_long_formation.csv)、[换位频率](expanded/evidence/group_long_frequencies.csv)、[先后扫描](expanded/evidence/long_lag.csv) |
| 同样的涨幅、成交增加，对谁更异常？ | 分别刻画各行业收益分位、滚动波动、市场上下行表现和成交常态。量与额用截至前一日的 60 日滚动中位数（至少 40 日）；价格残差尾部用前 120 日经验分位。分开比较总体活跃、行业异常活跃、样本内份额及价格方向；份额分母是各段固定行业集合，负相关有总和约束。选用经验分布和滚动标尺服务横向比较；本次未拟合 GARCH。 | [近段成交条件](baseline/amount_scan.py)、[长段活跃度与行业自身统计](expanded/history_scan.py) · [板块自身特征](expanded/evidence/long_own.csv)、[量价活动](expanded/evidence/long_activity.csv) |
| 一级指数有多大程度代表其内部？ | 2014 二级使用可以确认历史归属的子集，2021 版使用已发布二、三级日线；剥离共同市场后对照同父和跨父关系、父子涨跌背离。用中信有效日期归属匹配个股收益，在同一日期比较上涨比例、等权收益和前日成交额权重代理；该代理不是申万指数权重。 | [二级](expanded/layer_scan.py)、[三级](expanded/third_level.py)、[成分股旁证](expanded/pit_industry.py) · [二级覆盖](expanded/evidence/l2_coverage.csv)、[个股案例](expanded/evidence/citics_internal_cases.csv) |
| 更短时间内能复现同样的关系吗？ | 用行业指数分钟数据做只读聚合，比较半小时同窗和下一窗，按北京时间核对共同覆盖、收盘与量额；把盘中作为交叉参照，保留跨供应商收盘差异和 2025 年样本缺口。复算可使用分析源码目录中的聚合快照。 | [分钟聚合](baseline/minute_scan.py)、[聚合输入](baseline/minute_server_aggregate.json)、[本地对账](baseline/minute_finalize.py) · [分钟覆盖与对照](baseline/evidence/minute_summary.json) |

## 3. 为什么扩展，以及证据怎样联读

近段先用 31 个行业建立可逐对核查的日线和分钟证据。同日联动强于时序联系；但排名切换频繁，原表还无法判断是普涨普跌中的排序变化，还是一组真实转弱、另一组真实转强。于是补入固定群组、双方转折、成交份额与统一市场样本的复核。博士审阅后指出，仅从近段和关键部分出发仍不足以看清整体；扩到三版长历史和行业内部，检验相同行为是否随制度段、层级和时间尺度变化。两个范围属于同一次分析，不是两个另立的任务。

联读的顺序是：用市场调整和同交易日匹配比较板块，再用各板块自身的历史确认相对异常；遇到换位，查两边的实际相对收益和成交；遇到板指强弱背离，向下查子行业和可核对的个股广度。结果与图表见[正式报告](../../output/analysis-26-1123-1/Report.md)和[完整图文](../../output/analysis-26-1123-1/Report.html)。

## 4. 输入与执行

- 日线输入为 RQAlpha Plus 与旧版 RQAlpha 的指数数据包，版本哈希见[日线对账](expanded/evidence/source_and_matching_audit.json)。个股归属采用中信行业历史记录，行情和复权因子来自 RQAlpha Plus bundle。绝大部分正式统计截止 2026-08-20。分钟计算使用已有聚合输入，时间戳为北京时间。
- 2021 行业分类原始公开表和来源记录放在 [expanded/inputs/](expanded/inputs/)，供分类解析使用。已有分钟聚合快照是基准分析的复算输入。原始行情库、完整成分数据仍在既有数据位置。
- 项目根目录运行下列命令。默认执行长历史及层级扫描；附加 -Version baseline 则执行近期逐对、量价与分钟对账。复算读取现有输入，生成的证据和中间文件留在本分析的相应源码目录，可与正式交付逐项对照。正式报告是人工综合，复算不会自动重写报告。

    pwsh -NoProfile -File .\src\analysis-26-1123-1\reproduce.ps1

- 可用 -Bundle、-OldBundle、-Industry 指定同口径输入，-DryRun 只核查路径。Windows Python 及依赖版本、交付文件构成见[成果 README](../../output/analysis-26-1123-1/README.md)。

## 公开版复算输入

报告和现有分析证据可直接打开。复算需要自行取得具备相同字段和样本覆盖的 RQAlpha 日线索引包、旧版索引包及历史行业归属。

- 用 PowerShell 入口的 -Bundle、-OldBundle 和 -Industry 指定各输入。仅复算指数层级时可使用 -WithoutStockProxy。
- 分钟验证可复用本目录的分钟聚合快照。需要重做聚合时，用环境变量 QUANT_INDEX_MINUTE_DIR 指定行业指数分钟 Parquet 目录，再运行 baseline/minute_scan.py。
- 图表若需指定中文字体，用环境变量 QUANT_CHINESE_FONT 指向本机字体文件。
