"""Build the portable atlas from reviewed aggregate CSV files."""

from collections import Counter
import csv
import gzip
from html import escape
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
FIGURES = ROOT / "figures"
TABLES = {
    "market": ("structure_market_daily", "市场逐日汇总"),
    "sampleCompare": ("sample_comparison", "价格主样本与价量共同样本"),
    "marketDates": ("market_case_dates", "市场案例日期与成交背景"),
    "slices": ("structure_slices", "市场状态与时间尺度"),
    "groups": ("structure_groups", "各期群组成员"),
    "changes": ("structure_group_changes", "群组变动"),
    "handoff": ("handoff_group_frequencies", "固定群组接替与状态切片"),
    "handoffCases": ("handoff_examples", "固定群组接替的日期与份额"),
    "structureRobustness": ("group_change_robustness", "2024 半年度与替代基准复核"),
    "groupDiagnostics": ("structure_group_diagnostics", "群组内外相关"),
    "pairBench": ("pair_benchmark_tail", "行业对基准与共强共弱"),
    "pairDates": ("pair_influential_dates", "行业对影响日期"),
    "pairs": ("structure_pairs", "全量同期行业对"),
    "structureCases": ("structure_cases", "市场和群组案例"),
    "industry": ("temporal_industry", "行业分布与自身状态"),
    "rank": ("temporal_rank_persistence", "强弱延续与席位变动"),
    "strengthCases": ("temporal_strength_cases", "实际强弱与异常程度案例"),
    "lags": ("temporal_lags", "全量先后关系"),
    "lagNull": ("temporal_lag_null", "先后关系的扫描基线"),
    "amountPairs": ("amount_pair_correlations", "全量价量关系"),
    "conditions": ("amount_conditions", "价量双向条件对照"),
    "amountCases": ("amount_cases", "价量案例"),
    "amountOverview": ("amount_overview", "价量条件对照全表概述"),
}
PLOTS = {
    "market": ("structure_market", "市场共振与分化的时间轴"),
    "matrix": ("structure_matrix", "行业同期原始与市场调整关系"),
    "groups": ("structure_groups", "行业群组随时期变化"),
    "handoff": ("group_handoff", "领先换位、双向接替和成交份额"),
    "amount": ("amount_overview", "同期与次日价量条件的全表分布"),
    "bench": ("benchmark_sensitivity", "同样本宽基调整与配对基准对照"),
}


def find_summary(stem):
    for base in (EVIDENCE, ROOT):
        for suffix in (".csv", ".csv.gz"):
            path = base / (stem + suffix)
            if path.is_file():
                return path
    return None


def find_figure(stem):
    for base in (FIGURES, EVIDENCE, ROOT):
        for suffix in (".png", ".svg", ".jpg", ".webp"):
            path = base / (stem + suffix)
            if path.is_file():
                return path
    return None


def inline_row(key, row):
    if key == "amountPairs":
        return False
    return True


def typed(column, raw):
    if raw is None or raw.strip().lower() in {"", "nan", "<na>", "none", "null"}:
        return None
    value = raw.strip()
    if re.fullmatch(r"0[0-9]+", value):
        return value
    if column in {
        "code", "code_a", "code_b", "sector_a", "sector_b", "origin", "i", "j",
        "target", "source_code", "target_code", "larger_code", "rarer_code",
    }:
        return value
    try:
        numeric = float(value)
        if numeric == int(numeric):
            return int(numeric)
        return float(f"{numeric:.7g}")
    except (ValueError, OverflowError):
        return value


def read_table(key, stem, label):
    path = find_summary(stem)
    if path is None:
        return None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        if key == "conditions":
            view = {
                "source_code", "target_code", "metric", "comparison", "condition", "segment",
                "horizon", "n_high", "n_low", "matched_cells", "price_B_high_bps",
                "price_B_low_bps", "price_B_diff_bps", "win_B_diff_pp", "activity_B_diff",
            }
            columns = [column for column in columns if column in view]
        rows = []
        total = 0
        for row in reader:
            total += 1
            if inline_row(key, row):
                rows.append([typed(col, row.get(col)) for col in columns])
    return {
        "label": label,
        "path": path.relative_to(ROOT).as_posix(),
        "columns": columns,
        "rows": rows,
        "total": total,
    }


def discover_sectors(data):
    sectors = {}
    for key in ("groups", "industry"):
        table = data.get(key)
        if not table:
            continue
        for values in table["rows"]:
            row = dict(zip(table["columns"], values))
            code = str(row.get("code") or "")
            name = str(row.get("name") or row.get("industry") or code)
            if code.startswith("801"):
                sectors[code] = name
    return dict(sorted(sectors.items()))


def inventory_links(tables):
    links = {"report": None, "extra": [], "figures": []}
    for name in ("Report.html", "report.html", "Report.md", "report.md"):
        if (ROOT / name).is_file():
            links["report"] = name
            break
    embedded = {table["path"] for table in tables.values()}
    for name in ("amount_condition_strata.csv.gz", "amount_scan_meta.json"):
        if not (EVIDENCE / name).is_file() and (ROOT / name).is_file():
            links["extra"].append(name)
    if EVIDENCE.is_dir():
        for file in sorted(EVIDENCE.iterdir()):
            path = file.relative_to(ROOT).as_posix()
            if file.is_file() and path not in embedded and file.suffix in {".csv", ".gz", ".md", ".json", ".txt"}:
                links["extra"].append(path)
    return links


def main():
    tables = {}
    for key, (stem, label) in TABLES.items():
        table = read_table(key, stem, label)
        if table is not None:
            tables[key] = table
    plots = {}
    for key, (stem, label) in PLOTS.items():
        path = find_figure(stem)
        if path:
            plots[key] = {"label": label, "path": path.relative_to(ROOT).as_posix()}
    links = inventory_links(tables)
    if FIGURES.is_dir():
        used = {plot["path"] for plot in plots.values()}
        links["figures"] = [
            path.relative_to(ROOT).as_posix()
            for path in sorted(FIGURES.iterdir())
            if path.is_file()
            and path.suffix in {".png", ".svg", ".jpg", ".webp", ".pdf"}
            and path.relative_to(ROOT).as_posix() not in used
        ]
    payload = {
        "tables": tables,
        "sectors": discover_sectors(tables),
        "plots": plots,
        "links": links,
    }
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("<", r"\u003c")
    template = (ROOT / "atlas_template.html").read_text(encoding="utf-8-sig")
    title = escape("A 股板块轮动综合分析 · 图谱")
    html = template.replace("%%TITLE%%", title).replace("%%PAYLOAD%%", data)
    (ROOT / "atlas.html").write_text(html, encoding="utf-8")
    summary = Counter({key: len(table["rows"]) for key, table in tables.items()})
    print(f"atlas.html {len(html):,} characters; {len(payload['sectors'])} industries; {dict(summary)}")


if __name__ == "__main__":
    main()


