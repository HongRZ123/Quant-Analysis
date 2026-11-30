# 复算索罗斯繁荣／萧条模型的 A 股实验

实验冻结在 2026 年 8 月 20 日。行情个体取自此前的 A 股行业上涨研究。五张继承表保留版本、层级、代码和候选编号，研究使用的列、行数与原表哈希可以逐一核对。[方法](Methods.md) · [冻结目录](inherited/manifest.json) · [交付目录](../../output/analysis-26-1130-1/README.md)

## 直接读取一轮行情

从仓库根目录执行以下 Python 示例。逐日表中的价格以每版指数首日为 100；在此基础上可重新锚定到选中行情的起点。缺测和零分别保留。

```python
from pathlib import Path
import pandas as pd

tables = Path("output/analysis-26-1130-1/tables")
cases = pd.read_parquet(tables / "cases.parquet")
case = cases.loc[cases.candidate_id.eq("CSI_THEME-L0-931151-20250827-20260204")].iloc[0]
daily = pd.read_parquet(tables / "daily.parquet", filters=[
    ("version", "==", case.version), ("level", "==", int(case.level)), ("code", "==", case.code)
]).sort_values("date").reset_index(drop=True)
window = daily.iloc[int(case.left):int(case.right) + 1].copy()
window["price_from_start"] = 100 * window.price / daily.iloc[int(case.start)].price
print(window[["date", "price_from_start", "eps", "forecast", "multi5", "n_eps"]].tail())
```

用 `candidate_id` 连接继承表和事实关联表。用 `version, level, code` 连接日线与行情。日期偏移均是本版指数有效交易日的从零起算行号。全部变量有单位和定义。[字段字典](../../output/analysis-26-1130-1/tables/fields.csv)

## 从许可数据重新计算

正式执行入口为 [run.py](run.py)。运行环境为 64 位 Windows、Python 3.13.5、pandas 2.3.1、NumPy 1.26.4、SciPy 1.16.1、PyArrow 23.0.1、h5py 3.14.0、rqdatac 3.2.8.3、orjson 3.11.1 和 markdown-it-py 4.0.0。浏览器验收使用 Node.js 24.22.3 和 Chrome。原始公司记录通过具备相应数据权限的本地环境读取。

1. 将 `SOROS_BUNDLE` 指向包含 `stocks.h5`、`indexes.h5`、`split_factor.h5` 的 RQAlpha Plus 日线包，将 `SOROS_DATA_ROOT` 指向含 `factor_sources.json` 及其引用的财报和归母净利润业绩预告分片的档案根目录。清单的 `records["update_state.json"]` 下须有 `pit_import`、`pit_recent` 和 `daily.public_guidance.chunks`。历史同版文件通过 SHA-256 核对。[本次输入指纹](../../output/analysis-26-1130-1/tables/input_versions.json)
2. [inherited](inherited/) 中的五张表是本次使用的冻结输入。若持有前项原表，可从项目根目录执行 `python -B -X utf8 src/analysis-26-1130-1/inherit.py` 重建。
3. 运行环境提供 RQData 访问凭证。以下命令只补缺失分片，已完成的同版原始快照可以复用。抓取日期为 2026-11-30，归档研究截止日固定为 2026-08-20。供应商日后补录时，相同查询可能返回不同字节，复算本次版本应以清单为准。

```powershell
$study = 'src/analysis-26-1130-1'
foreach ($part in 'members','early','forecasts') {
    python -B -X utf8 "$study/acquire.py" $part --bundle $env:SOROS_BUNDLE --cap-mib 700
    if ($LASTEXITCODE -ne 0) { throw "Acquisition failed for $part" }
}
python -B -X utf8 "$study/run.py" all --bundle $env:SOROS_BUNDLE --data-root $env:SOROS_DATA_ROOT
```

按阶段重跑时，顺序为 `inputs → daily → cases → events → summary → report → verify`。单步将上述 `all` 替换为阶段名。`--private` 可指定私有缓存根目录，配套抓取参数为 `--dest <缓存根目录>/rq`。`inputs`、`daily`、`events` 读取原行情包，独立行情与限价核查也应向 `verify` 传入同一 `--bundle`。`report` 依赖已生成的表、名册与版本指纹。执行全流程需要保留公司级矩阵的磁盘空间。

## 计算和检查位置

- [observations.py](observations.py) 和 [panel.py](panel.py) 对齐首次财报、预测、历史名册、有效限价和交易日。
- [cases.py](cases.py) 和 [event_study.py](event_study.py) 生成独立区间、九组标记、报告到达、转折时距和研报修正事件。
- [statistics_tables.py](statistics_tables.py) 输出各分组、交叉频数、稳健性和自然季末对照。[facts.json](facts.json) 保留可追溯的公司与产业资料。
- [atlas.py](atlas.py)、[report.py](report.py) 和 [fieldbook.py](fieldbook.py) 生成按指数加载的图册、正文和字典。页面使用同目录的 `reader.html`、`reader.css` 和 `reader.js`。
- [verify.py](verify.py) 对所有日线、区间和图册文件核对，再独立重算抽样成员的 EPS 和最近五日多板比例。[计算核查](../../output/analysis-26-1130-1/tables/quality.json)
- [browser-check.mjs](browser-check.mjs) 使用独立 Chrome 158.0.8127.37 配置验收浏览器。可执行 `node src/analysis-26-1130-1/browser-check.mjs --root output/analysis-26-1130-1 --out src/analysis-26-1130-1/private/browser-local`。线上模式以 `--article <文章网址>` 替代 `--root`，从文章实际点击图册链接。
- [website-check.mjs](website-check.mjs) 使用网站现行附件收集器读取已导入文章，核实每个图册分片与源文件逐字节一致，同时核对机器数据与复算说明的固定提交链接。
- [published-files.py](published-files.py) 可用发布后的报告网址、上述收集器导出的报告目录和验收输出文件作为三个参数，逐个比对线上文件 SHA-256。
