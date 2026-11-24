from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from prepare_panel import INDUSTRIES
from pair_checks import market_adjusted


def med_pair_corr(data):
    corr = data.corr().to_numpy()
    return float(np.nanmedian(corr[np.triu_indices(len(corr), 1)]))


def source_amount_probe(bundle_path, amount):
    with h5py.File(bundle_path, "r") as data:
        records = data["801003.INDX"][:]
    day_index = pd.to_datetime(
        (records["datetime"] // 1_000_000).astype(str), format="%Y%m%d"
    )
    sw_a = pd.Series(records["total_turnover"], index=day_index)
    ratio = (amount[list(INDUSTRIES)].sum(axis=1, min_count=len(INDUSTRIES)) / sw_a).dropna()
    return {"n": len(ratio), "minimum": ratio.min(), "median": ratio.median(), "maximum": ratio.max()}


def make_benchmark_plot(pair, path):
    chinese = Path(os.environ.get("QUANT_CHINESE_FONT") or Path(os.environ.get("WINDIR", "")) / "Fonts" / "msyh.ttc")
    if chinese.exists():
        font_manager.fontManager.addfont(chinese)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=chinese).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.16, 1]})
    total = pair.query("state == 'all'").copy()
    ax.scatter(total["corr_raw"], total["corr_000985"], c="#24618b", s=14, alpha=.48, linewidth=0)
    ax.axhline(0, color="#9babb5", linewidth=1)
    ax.plot([-0.45, .95], [-0.45, .95], color="#c09860", linewidth=1, linestyle="--")
    ax.set(xlabel="原始日收益相关", ylabel="中证全指调整后相关", xlim=(-0.12,.95), ylim=(-.55, .90),
           title="465 个行业对的相关变化")
    labels = ["原始收益", "沪深 300", "中证 1000", "中证全指", "剔除双方后等权"]
    cols = ["corr_raw", "corr_000300", "corr_000852", "corr_000985", "corr_peer_excluded"]
    for y, col in enumerate(cols):
        q10, median, q90 = total[col].quantile([.1, .5, .9])
        bx.hlines(y, q10, q90, color="#8eaabe", linewidth=3)
        bx.scatter(median, y, color="#134a70", s=48, zorder=2)
        bx.text(median, y-.25, f"{median:.3f}", ha="center", fontsize=9, color="#183349")
    bx.axvline(0, color="#9babb5", linewidth=1, zorder=0)
    bx.set(yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels)-.6, -.55), xlim=(-.35, .80),
           title="中位数与第 10–90 分位")
    for axis in (ax,bx):
        axis.grid(alpha=.15)
        axis.spines[["top","right"]].set_visible(False)
    days = int(total['n'].median())
    fig.text(.08,.015,f"共同有效日 {days:,} 天。调整系数只使用此前数据。虚线表示调整前后相同。",fontsize=9,color="#4b5965")
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(path, dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--bundle", type=Path, default=Path.home() / ".rqalpha-plus/bundle/indexes.h5")
    cfg = ap.parse_args()
    path = cfg.workdir
    panel = pd.read_csv(path/"panel.csv", dtype={"code": str}, parse_dates=["date"])
    returns = (panel.assign(ret=panel.close / panel.prev_close - 1)
               .pivot(index="date", columns="code", values="ret").sort_index())
    amount = panel.pivot(index="date", columns="code", values="amount").sort_index()
    raw, market = returns[list(INDUSTRIES)], returns["000985"]
    residual = market_adjusted(raw, market)
    summed = amount[list(INDUSTRIES)].sum(axis=1, min_count=len(INDUSTRIES))
    rel_amount = summed / summed.shift(1).rolling(60, min_periods=40).median()
    relative = raw.sub(market, axis=0)
    absolute = relative.sub(relative.median(axis=1), axis=0).abs()
    concentrated = absolute.apply(lambda row: row.nlargest(3).sum() / row.sum()
                                  if row.notna().all() and row.sum() > 0 else np.nan, axis=1)
    context = pd.DataFrame({
        "benchmark": market, "positive_industries": raw.gt(0).sum(axis=1).where(raw.notna().all(axis=1)),
        "within_industry_iqr": raw.quantile(.75,axis=1) - raw.quantile(.25,axis=1),
        "top3_concentration_share": concentrated, "relative_31_total_amount": rel_amount,
        "mean_industry": raw.mean(axis=1),
    })
    categories = [
        ("widest_cross_section", context["within_industry_iqr"].idxmax()),
        ("highest_concentration", context["top3_concentration_share"].idxmax()),
        ("max_up_market", market.idxmax()),
        ("max_down_market", market.idxmin()),
        ("smallest_benchmark_return_when_all_industries_up", market[context.positive_industries.eq(31)].idxmin()),
    ]
    cases = []
    for case_type, date in categories:
        r = raw.loc[date]
        row = context.loc[date].to_dict()
        row.update({
            "case": case_type, "date": date.date().isoformat(),
            "strongest_industry": r.idxmax(), "strongest_raw": r.max(),
            "weakest_industry": r.idxmin(), "weakest_raw": r.min(),
        })
        cases.append(row)
    pd.DataFrame(cases).to_csv(path / "evidence" / "market_case_dates.csv", index=False,
                               encoding="utf-8-sig", float_format="%.8g")
    amount_meta = json.loads((path / "evidence" / "amount_scan_meta.json").read_text(encoding="utf-8"))
    origins = raw.index[(raw.index >= amount_meta["origin_start"]) & (raw.index <= amount_meta["origin_end"])]
    audited_dates = raw.dropna().index
    price_joint_mask = returns[["000985",*INDUSTRIES]].notna().all(axis=1) & amount[list(INDUSTRIES)].notna().all(axis=1)
    standalone = amount[list(INDUSTRIES)].notna().all(axis=1)
    samples = {
        "price": audited_dates,
        "joint_fields_no_feature_warmup": raw.index[price_joint_mask],
        "joint_fixed_condition_origins": origins,
    }
    by_samples = pd.DataFrame([
        {"sample": name, "n_raw": len(dates), "raw_median_pair_corr": med_pair_corr(raw.loc[dates]),
         "n_residual": len(residual.loc[dates].dropna()),
         "adjusted_median_pair_corr": med_pair_corr(residual.loc[dates]),
         "first": dates.min().date().isoformat(), "last": dates.max().date().isoformat()}
        for name, dates in samples.items()
    ])
    by_samples.to_csv(path / "evidence" / "sample_comparison.csv", index=False,
                      encoding="utf-8-sig", float_format="%.8g")
    ratio = source_amount_probe(cfg.bundle, amount)
    pair = pd.read_csv(path/"evidence"/"pair_benchmark_tail.csv", dtype={"i":str,"j":str})
    make_benchmark_plot(pair, path / "figures" / "benchmark_sensitivity.png")
    summary = {
        "source_scope_probe_sw_a_amount": ratio,
        "sample_summaries": by_samples.to_dict(orient="records"),
        "concentration_median": context["top3_concentration_share"].median(),
        "first_sample_volume_complete_dates": int(standalone.sum()),
        "selected_cases": cases,
        "selected_influential_pair_counts": pd.read_csv(path/"evidence"/"pair_influential_dates.csv")["date"].value_counts().head(6).to_dict(),
    }
    (path / "evidence" / "integrated_checks.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

