# A 股板块轮动综合分析

## 分析概述

以申万 2021 一级行业指数观察 A 股共同波动、群组结构、分化、时序及价格和成交额的联合变化。31 行业、465 个无向行业对、930 个有向行业对。

先在普通浏览器打开 [Report.html](Report.html)。[atlas.html](atlas.html) 提供市场、群组与行业三个入口。请先解压整个 ZIP，以保留相对链接。

## 元信息

- 数据源为本机 RQAlpha Plus 日线索引包，默认位置为 本次分析输入。文件 SHA-256、大小和取数版本见 [data_quality.json](evidence/data_quality.json)。共同交易日 1,137 天（北京时间，2021-12-13 至 2026-08-20），日收益始于 2021-12-14，共 1,136 天。统一前后段分界为 2024-07-01。
- 宽基为中证全指，沪深 300、中证 1000 和逐对排除双方的其余行业等权参照用于复查。市场与群组、逐对敏感度、时间、成交分析的特征预热各有明确门槛，统计表逐项附有效样本数。
- 行业份额分母为固定 31 个行业的合计成交额，成交强度基线只使用此前成交。缩放和跨基准的核对写入报告。各模块的日期、口径、分层和不适用项可从报告进入对应工具输出。
- 复算在本机 Windows PowerShell 用 Python 3.13.5。使用 pandas 2.3.1、NumPy 1.26.4、h5py 3.14.0，SciPy 1.16.1 和 Matplotlib 3.10.5。从 Quant 根目录调用复算入口 reproduce.ps1 -Version baseline，结果写入本分析的 baseline 源码目录，包括 panel.csv、evidence/、figures/、atlas.html，报告正文以人工复核后的综合结果为准。
- 交付包排除 panel.csv、原始行情库、连接配置和凭证。CSV 用 UTF-8。体积较大的量价表以 .csv.gz 提供，解压后可在任何 CSV 工具查看。

- 分钟补核在 历史分钟数据源 的现有 Python 3.13.5、pandas 2.3.3、NumPy 2.4.2 和 PyArrow 24.0.0 环境以只读方式执行 [minute_scan.py](../../../src/analysis-26-1123-1/baseline/minute_scan.py)。证据包保留其聚合输出 [minute_server_aggregate.json](../../../src/analysis-26-1123-1/baseline/minute_server_aggregate.json)。本机运行 [minute_finalize.py](../../../src/analysis-26-1123-1/baseline/minute_finalize.py) 可用该聚合输出与日线面板复算图表。复算入口检测到聚合文件时自动执行此步，无需连接服务器。逐代码来源文件的更新时间和大小见 [minute_coverage.csv](evidence/minute_coverage.csv)。

## 分析结果的文件构成

| 文件 | 内容 |
| --- | --- |
| [Report.html](Report.html) · [atlas.html](atlas.html) | 综合图文报告和交互证据检索。 |
| [coverage.csv](evidence/coverage.csv) · [sample_comparison.csv](evidence/sample_comparison.csv) · [market_case_dates.csv](evidence/market_case_dates.csv) | 样本验收、价格和价量共同样本复算、典型市场日期。 |
| [structure_slices.csv](evidence/structure_slices.csv) · [structure_groups.csv](evidence/structure_groups.csv) · [structure_group_changes.csv](evidence/structure_group_changes.csv) · [structure_cases.csv](evidence/structure_cases.csv) | 市场滚动和分段、群组成员、群组对照与实际案例。 |
| [pair_benchmark_tail.csv](evidence/pair_benchmark_tail.csv) · [pair_influential_dates.csv](evidence/pair_influential_dates.csv) | 465 对行业的原始、多个宽基残差、尾部关系、影响日期。 |
| [temporal_industry.csv](evidence/temporal_industry.csv) · [temporal_rank_persistence.csv](evidence/temporal_rank_persistence.csv) · [temporal_lags.csv](evidence/temporal_lags.csv) | 行业分布、非重叠排名切换及全部有向时序对照。 |
| [amount_overview.csv](evidence/amount_overview.csv) · [amount_conditions.csv.gz](evidence/amount_conditions.csv.gz) · [amount_condition_strata.csv.gz](evidence/amount_condition_strata.csv.gz) · [amount_pair_correlations.csv](evidence/amount_pair_correlations.csv) | 行业成交与价格条件对照、分层核算、全量成交关联。 |
| [minute_summary.json](evidence/minute_summary.json) · [minute_pair_check.csv](evidence/minute_pair_check.csv) · [minute_cases.csv](evidence/minute_cases.csv) · [minute_daily_reconciliation.csv](evidence/minute_daily_reconciliation.csv) | 盘中共同覆盖、同日线匹配的联动对照、时间窗案例与跨来源核对。 |
| [handoff_group_frequencies.csv](evidence/handoff_group_frequencies.csv) · [handoff_transitions.csv](evidence/handoff_transitions.csv) · [handoff_examples.csv](evidence/handoff_examples.csv) · [group_change_robustness.csv](evidence/group_change_robustness.csv) · [pair_break_robustness.csv](evidence/pair_break_robustness.csv) | 固定群组接替、市场状态与案例，及统一删日和匹配样本复查。 |
| [reproduce.py](../../../src/analysis-26-1123-1/baseline/reproduce.py) | 复算入口。调用 [prepare_panel.py](../../../src/analysis-26-1123-1/baseline/prepare_panel.py)、[structure.py](../../../src/analysis-26-1123-1/baseline/structure.py)、[pair_checks.py](../../../src/analysis-26-1123-1/baseline/pair_checks.py)、[case_checks.py](../../../src/analysis-26-1123-1/baseline/case_checks.py)、[temporal.py](../../../src/analysis-26-1123-1/baseline/temporal.py)、[amount_scan.py](../../../src/analysis-26-1123-1/baseline/amount_scan.py) 、[validate_cases.py](../../../src/analysis-26-1123-1/baseline/validate_cases.py)、[group_transition.py](../../../src/analysis-26-1123-1/baseline/group_transition.py) 与 [build_atlas.py](../../../src/analysis-26-1123-1/baseline/build_atlas.py)。 |


