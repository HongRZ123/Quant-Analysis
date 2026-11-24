from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_panel import INDUSTRIES


GROUP_NAMES = {
    "tech": "电子／计算机／传媒／通信",
    "construction": "地产／建材／建筑装饰",
    "energy": "煤炭／石油石化",
    "all_industries": "31 行业",
    "benchmark": "沪深 300",
}
COLORS = dict(zip(GROUP_NAMES, ["#2c72a7", "#bf5c45", "#2d806e", "#814f91", "#536171"]))


def read_local_panel(path):
    return pd.read_csv(path, dtype={"code": str}, parse_dates=["date"])


def reconcile_minutes(remote_records, panel):
    minutes = pd.DataFrame(remote_records)
    minutes["date"] = pd.to_datetime(minutes["date"])
    fields = ["code", "date", "close", "volume", "amount"]
    check = minutes.merge(panel[fields], on=["date", "code"], suffixes=("_minute", "_daily"), validate="one_to_one")
    last = check["close_minute"]
    check["absolute_close_point_gap"] = (last - check["close_daily"]).abs()
    check["close_gap_bps"] = (last / check["close_daily"] - 1) * 10_000
    for field in ("amount", "volume"):
        check[f"{field}_sum_daily_ratio"] = check[f"{field}_minute"] / check[f"{field}_daily"]
        check[f"{field}_last_daily_ratio"] = check[f"last_{field}"] / check[f"{field}_daily"]
    return check


def daily_on_matched_dates(panel, included_dates, ready_dates):
    wide = panel.assign(ret=panel["close"] / panel["prev_close"] - 1).pivot(index="date", columns="code", values="ret")
    ready = wide.loc[pd.to_datetime(ready_dates), ["000300", *INDUSTRIES]]
    raw = ready[list(INDUSTRIES)]
    market = ready["000300"]
    moments = market.rolling(60, min_periods=40)
    beta = raw.rolling(60, min_periods=40).cov(market).shift().div(moments.var().shift(), axis=0)
    prior_mean = raw.rolling(60, min_periods=40).mean().shift()
    residual = raw - prior_mean - beta.mul(market - moments.mean().shift(), axis=0)
    common = pd.to_datetime(included_dates)
    if ready.loc[common].isna().any(axis=None) or residual.loc[common].isna().any(axis=None):
        raise ValueError("Intraday and daily case days are not comparable.")
    return raw.loc[common].corr(), residual.loc[common].corr()


def save_plot(cases, date, output, amount_usable):
    china = Path(os.environ.get("QUANT_CHINESE_FONT") or Path(os.environ.get("WINDIR", "")) / "Fonts" / "msyh.ttc")
    if china.exists():
        font_manager.fontManager.addfont(china)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=china).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    actual = cases.loc[cases["date"].eq(date)].copy()
    with_anchor = actual["opening_gap_pct"].notna().all()
    if amount_usable:
        fig, (price_axis, amount_axis) = plt.subplots(1, 2, figsize=(12, 4.9))
    else:
        fig, price_axis = plt.subplots(1, 1, figsize=(7, 4.9))
    extra = int(with_anchor)
    tick_info = actual.loc[actual["group"].eq("benchmark")].sort_values("slot")
    for group in ("tech", "construction", "energy", "benchmark"):
        rows = actual.loc[actual["group"].eq(group)].sort_values("slot")
        y = rows["change_from_prior_close_pct"] if with_anchor else rows["intraday_from_open_pct"]
        if with_anchor:
            y = [rows["opening_gap_pct"].iloc[0], *y]
        price_axis.plot(range(len(y)), y, marker="o", markersize=3.5, color=COLORS[group], label=GROUP_NAMES[group])
    price_labels = [*["开盘"]*extra, *tick_info["time"]]
    price_axis.set_xticks(range(len(price_labels)), price_labels, rotation=32, ha="right")
    price_axis.set(ylabel="相对前收涨跌（%）" if with_anchor else "相对开盘涨跌（%）", title="群组价格与宽基")
    price_axis.axvline(3.5 + extra, linewidth=1, color="#c0c8ce", linestyle="--")
    price_axis.legend(fontsize=8.5, frameon=False, loc="best")
    if amount_usable:
        for group in ("all_industries", "tech", "construction", "energy"):
            rows = actual.loc[actual["group"].eq(group)].sort_values("slot")
            amount_axis.plot(rows["slot"], rows["slot_amount_factor"], marker="o", markersize=3.5,
                             color=COLORS[group], label=GROUP_NAMES[group])
        amount_axis.axhline(1, linewidth=1, color="#a4afb6")
        amount_axis.axvline(3.5, linewidth=1, color="#c0c8ce", linestyle="--")
        amount_axis.set_xticks(tick_info["slot"], tick_info["time"], rotation=32, ha="right")
        amount_axis.set(ylabel="对过去同一时段中位数的倍数", title="30 分钟成交额")
        amount_axis.legend(fontsize=8.5, frameon=False, loc="best")
    for axis in fig.axes:
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)
    fig.suptitle(f"{date} · 盘中价格与成交路径", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(output, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = root / "evidence"
    raw = json.loads(args.aggregate.read_text(encoding="utf-8-sig"))
    summary = raw["summary"]
    coverage = pd.DataFrame(raw["coverage"])
    daily_coverage = pd.DataFrame(raw["coverage_dates"])
    daily_coverage["date"] = pd.to_datetime(daily_coverage["date"]).dt.date.astype(str)
    price_days_to_daily_end = daily_coverage.loc[
        daily_coverage["price_codes"].eq(summary["all_codes"]) & daily_coverage["date"].le("2026-08-20"), "date"
    ].tolist()
    panel = read_local_panel(root / "panel.csv")
    checks = reconcile_minutes(raw["reconciliation"], panel)
    complete = checks.loc[checks["full_amount"]]
    summary["coverage_by_year"] = (
        daily_coverage.assign(year=daily_coverage["date"].str[:4])
        .groupby("year").agg(calendar=("date","size"),
            all_code_price=("price_codes", lambda values: int(values.eq(summary["all_codes"]).sum())))
        .to_dict(orient="index"))
    amount_summary = {
        "groups_reconciled": len(complete),
        "daily_amount_sum_ratio": complete["amount_sum_daily_ratio"].quantile([0,.1,.5,.9,1]).to_dict(),
        "daily_volume_sum_ratio": complete["volume_sum_daily_ratio"].quantile([0,.1,.5,.9,1]).to_dict(),
        "daily_amount_within_two_percent": int(complete["amount_sum_daily_ratio"].between(.98,1.02).sum()),
        "daily_volume_within_two_percent": int(complete["volume_sum_daily_ratio"].between(.98,1.02).sum()),
        "median_last_minute_amount_ratio": float(complete["amount_last_daily_ratio"].median()),
        "median_last_minute_volume_ratio": float(complete["volume_last_daily_ratio"].median()),
        "close_max_abs_diff": float(complete["absolute_close_point_gap"].max()),
        "close_abs_difference_over_one_bp": int(complete["close_gap_bps"].abs().gt(1).sum()),
        "largest_absolute_close_difference_bps": float(complete["close_gap_bps"].abs().max()),
    }
    amount_supported = (
        len(complete) >= 50
        and .9 <= amount_summary["daily_amount_sum_ratio"][.5] <= 1.08
        and amount_summary["median_last_minute_amount_ratio"] < .2
        and amount_summary["daily_amount_within_two_percent"] >= .7*len(complete)
    )
    summary["amount_increment_check"] = amount_summary
    summary["case_amount_display_verified"] = bool(amount_supported)
    ret_raw, ret_adjusted = daily_on_matched_dates(panel, raw["comparison_days"], price_days_to_daily_end)
    pairs = pd.DataFrame(raw["pairs"])
    pairs["daily_raw_on_matched_dates"] = [ret_raw.at[i, j] for i, j in zip(pairs.i, pairs.j)]
    pairs["daily_adj_000300_on_matched_dates"] = [ret_adjusted.at[i, j] for i, j in zip(pairs.i, pairs.j)]
    summary["daily_matched_raw_correlation_median"] = float(pairs["daily_raw_on_matched_dates"].median())
    summary["daily_matched_000300_correlation_median"] = float(pairs["daily_adj_000300_on_matched_dates"].median())
    summary["local_individual_stock_minute"] = {
        "source": "Individual stock minute archive",
        "first": "2026-03-02", "last": "2026-09-24", "trading_days": 144,
        "security_count": 5226, "excludes_suspended_records": True, "trade_count_field": False,
        "time_zone": "Asia/Shanghai, naive", "scope": "individual stock archive, excluded from sector study",
    }
    targets = {("801950","801960"),("801960","801950"),("801750","801770"),("801770","801750")}
    summary["price_examples"] = pairs.loc[[pair in targets for pair in zip(pairs.i, pairs.j)]].to_dict(orient="records")
    for name, frame in {
        "minute_coverage": coverage, "minute_coverage_dates": daily_coverage,
        "minute_daily_reconciliation": checks, "minute_pair_check": pairs,
        "minute_cases": pd.DataFrame(raw["cases"]),
        "minute_comparison_days": pd.DataFrame({"date": raw["comparison_days"]}),
    }.items():
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    priority = ["2024-10-08", "2026-07-20", "2024-09-30", "2025-04-07", "2026-08-20"]
    chosen = next(date for date in priority if date in summary["available_cases"])
    summary["figure_case"] = chosen
    save_plot(pd.DataFrame(raw["cases"]), chosen, root / "figures" / "minute_price_amount_case.png", amount_supported)
    (out / "minute_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

