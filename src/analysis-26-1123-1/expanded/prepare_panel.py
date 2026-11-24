from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


INDUSTRIES = {
    "801010": "农林牧渔", "801030": "基础化工", "801040": "钢铁", "801050": "有色金属",
    "801080": "电子", "801110": "家用电器", "801120": "食品饮料", "801130": "纺织服饰",
    "801140": "轻工制造", "801150": "医药生物", "801160": "公用事业", "801170": "交通运输",
    "801180": "房地产", "801200": "商贸零售", "801210": "社会服务", "801230": "综合",
    "801710": "建筑材料", "801720": "建筑装饰", "801730": "电力设备", "801740": "国防军工",
    "801750": "计算机", "801760": "传媒", "801770": "通信", "801780": "银行",
    "801790": "非银金融", "801880": "汽车", "801890": "机械设备", "801950": "煤炭",
    "801960": "石油石化", "801970": "环保", "801980": "美容护理",
}
BENCHMARKS = {"000985": "中证全指", "000300": "沪深300", "000852": "中证1000"}
FIELDS = ("date", "code", "name", "open", "close", "prev_close", "volume", "amount")


def load_series(bundle, code, name, start, end):
    bundle_key = f"{code}.INDX" if code in INDUSTRIES else f"{code}.XSHG"
    array = bundle[bundle_key][:]
    frame = pd.DataFrame.from_records(array)
    frame["date"] = pd.to_datetime(
        (frame.pop("datetime") // 1_000_000).astype(str), format="%Y%m%d", errors="raise"
    )
    frame = frame.loc[frame["date"].between(start, end)].sort_values("date").copy()
    if frame.empty or frame["date"].duplicated().any():
        raise ValueError(f"No rows or duplicated dates for {bundle_key}")
    frame = frame.set_index("date").rename(columns={"total_turnover": "amount"})
    frame["code"] = code
    frame["name"] = name
    return frame


def valid_positive(series):
    return np.isfinite(series) & series.gt(0)


def audit_and_panel(bundle, start, end):
    assets = {**INDUSTRIES, **BENCHMARKS}
    series = {code: load_series(bundle, code, name, start, end) for code, name in assets.items()}
    calendar = series["000985"].index
    audit_rows = []
    pieces = []
    for code, frame in series.items():
        outside = frame.index.difference(calendar)
        aligned = frame.reindex(calendar)
        price_ok = valid_positive(aligned["close"])
        previous = aligned["close"].shift()
        adjacent = valid_positive(previous) & valid_positive(aligned["prev_close"])
        prev_difference = (aligned["prev_close"] - previous).abs()
        mismatch_count = int((adjacent & prev_difference.gt(0.0001)).sum())
        comparable = price_ok & adjacent & prev_difference.le(0.0001)
        open_ok = valid_positive(aligned["open"])
        amount_ok = valid_positive(aligned["amount"])
        volume_ok = valid_positive(aligned["volume"])
        invalid_range = (
            aligned["high"].lt(aligned[["open", "close"]].max(axis=1) - 0.0001)
            | aligned["low"].gt(aligned[["open", "close"]].min(axis=1) + 0.0001)
        )
        audit_rows.append({
            "code": code, "name": assets[code], "kind": "industry" if code in INDUSTRIES else "benchmark",
            "first": frame.index.min().date().isoformat(), "last": frame.index.max().date().isoformat(),
            "source_days": len(frame), "missing_days": int(len(calendar.difference(frame.index))),
            "outside_benchmark_calendar": len(outside), "valid_close_days": int(price_ok.sum()),
            "bad_open_days": int((~open_ok).sum()), "inconsistent_ohlc_days": int(invalid_range.sum()),
            "prev_close_mismatches_gt_0.0001": mismatch_count,
            "valid_return_days": int(comparable.sum()), "valid_amount_days": int(amount_ok.sum()),
            "valid_volume_days": int(volume_ok.sum()),
        })
        aligned["close"] = aligned["close"].where(price_ok)
        aligned["prev_close"] = aligned["prev_close"].where(comparable)
        aligned["open"] = aligned["open"].where(open_ok)
        aligned["amount"] = aligned["amount"].where(amount_ok)
        aligned["volume"] = aligned["volume"].where(volume_ok)
        aligned["code"] = code
        aligned["name"] = assets[code]
        pieces.append(aligned.reset_index()[list(FIELDS)])
    return pd.concat(pieces, ignore_index=True).sort_values(["date", "code"]), pd.DataFrame(audit_rows)


def characterize_denominator(panel):
    amount = panel.pivot(index="date", columns="code", values="amount")
    volume = panel.pivot(index="date", columns="code", values="volume")
    group_amount = amount[list(INDUSTRIES)].sum(axis=1, min_count=len(INDUSTRIES))
    group_volume = volume[list(INDUSTRIES)].sum(axis=1, min_count=len(INDUSTRIES))
    ratio = group_amount / amount["000985"]
    day_checks = pd.DataFrame({
        "fixed_sample_amount": group_amount,
        "csi_all_share_index_amount": amount["000985"],
        "sample_to_index_amount_ratio": ratio,
        "sample_to_index_volume_ratio": group_volume / volume["000985"],
    })
    dates = sorted({day_checks.index[0], day_checks.index[-1], ratio.idxmin(), ratio.idxmax()})
    return day_checks, day_checks.loc[dates]


def main():
    parser = argparse.ArgumentParser(description="Audit and align the Shenwan L1 price/amount panel.")
    parser.add_argument("--bundle", type=Path, default=Path.home() / ".rqalpha-plus/bundle/indexes.h5")
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--start", default="2021-12-13")
    parser.add_argument("--end", default="2026-08-20")
    args = parser.parse_args()
    evidence = args.outdir / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.bundle, "r") as bundle:
        panel, coverage = audit_and_panel(bundle, pd.Timestamp(args.start), pd.Timestamp(args.end))
    panel.to_csv(args.outdir / "panel.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    coverage.to_csv(evidence / "coverage.csv", index=False, encoding="utf-8-sig")
    days, examples = characterize_denominator(panel)
    examples.to_csv(evidence / "denominator_examples.csv", encoding="utf-8-sig")
    wide_return = (panel.assign(ret=panel["close"] / panel["prev_close"] - 1)
                   .pivot(index="date", columns="code", values="ret"))
    wide_amount = panel.pivot(index="date", columns="code", values="amount")
    price_mask = wide_return[list(INDUSTRIES) + ["000985"]].notna().all(axis=1)
    joint_mask = price_mask & wide_amount[list(INDUSTRIES)].notna().all(axis=1)
    ratio = days["sample_to_index_amount_ratio"].dropna()
    with args.bundle.open("rb") as file:
        source_hash = hashlib.file_digest(file, "sha256").hexdigest()
    summary = {
        "source": "RQAlpha index bundle", "source_bytes": args.bundle.stat().st_size, "source_sha256": source_hash,
        "source_modified_utc": pd.Timestamp(args.bundle.stat().st_mtime, unit="s", tz="UTC").isoformat(),
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "h5py": h5py.__version__,
        "industries": len(INDUSTRIES), "benchmark_count": len(BENCHMARKS), "calendar_days": len(days),
        "first_calendar_day": days.index.min().date().isoformat(), "last_calendar_day": days.index.max().date().isoformat(),
        "common_price_days": int(price_mask.sum()), "joint_price_amount_days": int(joint_mask.sum()),
        "first_common_return": wide_return.index[price_mask][0].date().isoformat(),
        "industry_price_quality_sums": coverage.loc[coverage.kind.eq("industry"),
            ["missing_days", "outside_benchmark_calendar", "bad_open_days", "inconsistent_ohlc_days",
             "prev_close_mismatches_gt_0.0001"]].sum().to_dict(),
        "amount_ratio": {"n": len(ratio), "min": ratio.min(), "median": ratio.median(),
                         "max": ratio.max(), "above_one_days": int(ratio.gt(1).sum())},
        "volume_ratio_above_one_days": int(days["sample_to_index_volume_ratio"].gt(1).sum()),
        "max_absolute_industry_return": float(wide_return[list(INDUSTRIES)].abs().max().max()),
    }
    (evidence / "data_quality.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

