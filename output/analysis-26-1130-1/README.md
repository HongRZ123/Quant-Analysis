# 索罗斯繁荣／萧条模型在 A 股市场中的实证实验

## 分析概述

从前项行业上涨研究的 51,398 个候选出发，逐轮保留形成前、上涨段、结束后的价格、每股收益、经营活动、市场预期和交易行为。九组可独立出现的数值现象对应原著 AB 至 HI 的观测问题。自然季末、研报修正日及可追溯的公告另提供对照。[完整报告与可检索图册](Report.html) · [文章概述](Report.md) · [实验设计](../../src/analysis-26-1130-1/Methods.md)

## 元信息

- 编号为 `analysis-26-1130-1`。观察区间为 2005-01-04 至 2026-08-20，使用沪深交易日和北京时间。数据冻结于 2026-11-30。涉及 567 条申万分版分级和中证主题序列（458 个不同代码）。题材包括光伏产业、创新药产业。
- 继承主行情 11,065 段、内部短行情 36,628 段、近重复异口径 3,705 段，保留 78,319 条方法检测和 140,059 条区间关系。每段最多向前 126 个交易日、向后 252 个交易日，另设完整窗口和严格入库口径。自然季末对照独立选择申万一级行业。[继承表与原表指纹](../../src/analysis-26-1130-1/inherited/manifest.json)
- 数据来自 RQAlpha Plus 行情、RQData 历史成分和 PIT 财务及公司研报、项目归档的公司归母净利润业绩预告，以及事实表列明的公司和政府公开资料。逐日财务分母按历史名册，券商样本按固定股票代码哈希抽取四分之一。日期、口径、阈值和可得性要求见设计及字段字典。
- 正式入口为 [run.py](../../src/analysis-26-1130-1/run.py)，执行参数为 `all --bundle <日线包> --data-root <数据档案根目录>`。本次使用 Windows、Python 3.13.5、Node.js 24.22.3。依赖版本、输入契约、分阶段运行及可直接使用的单段提取例子见[复算说明](../../src/analysis-26-1130-1/README.md)。
- 图册在点击后按指数取数据，重复选择复用同页缓存。冷启动只需主 HTML，CSS、导航、行业索引和交互代码内置；主站图标是可选资源。567 个图册文件合计 72,906,972 字节，最大 323,596 字节。精确主文件长度在[计算核查](tables/quality.json)中。
- 网页在本地 HTTP 下检查 1440 像素桌面与 390 像素手机、两行业及不同案例、四类图、逐日读数、同页缓存、刷新／返回、快速切换、慢响应和失败重试。另外实际下载了所选案例的 364 日 CSV 并核对首末日。线上从正式文章点击图册，重做桌面和手机视口交互，并逐文件下载核对全部 585 个文件和 74,331,979 字节。移动端采用 Chrome 设备视口模拟。
- 已首次导入 Quant Analysis Report，3 个跨目录链接固定到公开证据提交。网站发布版本为 `20261130-160642`，网站主 HTML 为 98,986 字节。主站既有静态校验器无法识别行情深链和独立挂载的 Brio 入口；在 Quant 的私有副本中核对真实行情及入口，使用主站相同的完整构建、打包和激活程序完成发布。共享校验器保留原版。[网站文章](https://hongrz.me/journal/suo-luo-si-fan-rong-xiao-tiao-mo-xing-zai-a-gu-shi-chang-zhong-de-shi-zheng-shi-yan/) · [当次图册](https://hongrz.me/media/reports/20177c04-e1c0-4e3d-bc63-5c66372975b3/af99cf5aa161195fd83cc7d7/Report.html) · [发布与浏览器验收](tables/website_acceptance.json)

## 分析结果的文件构成

| 文件 | 可用于 |
| --- | --- |
| [Report.md](Report.md) · [Report.html](Report.html) | 阅读概述或查找任一轮行情，比较两轮走势，导出选中区间每日 CSV |
| [逐行情数据](tables/cases.parquet) · [逐指数交易日数据](tables/daily.parquet) · [字段和单位](tables/fields.csv) | 用 51,398 个候选和 768,889 个指数交易日观测构造单轮或跨轮样本 |
| [各组现象](tables/phenomena.csv) · [数值分布](tables/distributions.csv) · [两两组合](tables/cooccurrence.csv) · [敏感性](tables/sensitivity.csv) | 按口径、行业、层级、年代及行情类型提取数量、有效分母和缺测 |
| [预测与实际](tables/expectation_pairs.csv) · [修正前后相对收益](tables/revision_returns.csv) | 核对券商 EPS 和公司业绩预告的分年兑现情况及研报修正事件 |
| [自然季末对照](tables/calendar_controls.csv) · [逐季秩相关](tables/quarter_correlations.csv) · [跨季度统计](tables/forward_associations.csv) | 复查先前价格与下一季度单季经营量的时序关系及区块重采样区间 |
| [历史事实](tables/facts.csv) · [事实与行情链接](tables/fact_links.csv) | 检索事件日、披露日、出处及受关联的历史观察窗口 |
| [样本覆盖](tables/coverage.json) · [输入指纹](tables/input_versions.json) · [计算核查](tables/quality.json) | 检查样本、底层版本、独立复核及图册字节一致性 |
| [逐指数文件索引](assets/index.html) · [图册指纹与行数](tables/atlas_manifest.json) | 逐项核对网站分片和机器可读表，按需取得单个指数的日线、个案和关系 |
| [网站和浏览器验收](tables/website_acceptance.json) | 核实发布版本、文章与图册地址、网站分片、文件指纹和测试视口 |
