# analysis-26-1123-1｜A 股板块轮动综合扫描

## 分析概述

从板指的价格和成交出发，对照市场共同波动、板块及群组之间的关系、板块自身的波动与成交特征，以及内部成分广度。日线分申万分类版本计算，分钟资料用于盘中交叉核对。

## 元信息

- 日线原始覆盖 2005-01-04 至 2026-08-20，共 5,251 个分类段内收益日；2003、2014、2021 版申万一级分别覆盖 23、28、31 个行业。二三级使用可核对的历史代码；成分股交叉核对使用按日匹配的中信归属。
- 数据来自 RQAlpha Plus 与旧版 RQAlpha 指数日线 HDF5、历史行业归属、股票日线及复权因子，以及行业指数分钟数据的历史聚合快照。[日线来源与版本](../../src/analysis-26-1123-1/expanded/evidence/source_and_matching_audit.json) · [分钟核对](../../src/analysis-26-1123-1/baseline/evidence/minute_summary.json)
- 长期统一比较以申万 A 指为市场参照；近段保留多个宽基与剔除双方的行业等权参照。价格和成交主要使用截至前一交易日的 120 日和 60 日标尺。
- 运行环境为 Windows PowerShell、Python 3.13.5、pandas 2.3.1、NumPy 1.26.4、h5py 3.14.0、SciPy 1.16.1、Matplotlib 3.10.5、PyArrow 23.0.1。[公开版复算输入](../../src/analysis-26-1123-1/README.md#公开版复算输入)
- [复算入口](../../src/analysis-26-1123-1/reproduce.ps1)：从 Quant 根目录运行下列命令；加 -Version baseline 复算近段证据，加 -DryRun 检查路径。可用 -Bundle、-OldBundle、-Industry 指定本地输入。分析起点、口径、证据和完整执行链见[分析工作记录](../../src/analysis-26-1123-1/README.md)。复算在本分析源码目录内直接执行；正式交付保持原样。分钟复算复用已归档的聚合，无需连接服务器。

    pwsh -NoProfile -File .\src\analysis-26-1123-1\reproduce.ps1

- [支撑证据索引](../../src/analysis-26-1123-1/expanded/Evidence.html)位于同编号工作目录。

## 分析结果的文件构成

- [Report.md](Report.md) · [Report.html](Report.html)为正式报告与完整图文。
- [long_market_regimes.png](long_market_regimes.png)为跨分类段的市场共振对照。
- [l2_coherence.png](l2_coherence.png)为二级行业同母与跨母相关对照。
- [citics_internal_breadth.png](citics_internal_breadth.png)为行业内部上涨广度与加权收益旁证。
- [reference_minute_price_amount_case.png](reference_minute_price_amount_case.png)为盘中价格与成交案例。
