"""Daily SW sector price/amount relationships on a fixed, complete joint sample."""

import argparse
import csv
import gzip
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd


STATE_NAMES = {
    0: "market_down_quiet",
    1: "market_down_active",
    2: "market_up_quiet",
    3: "market_up_active",
}
OUTCOMES = (
    "price_B", "raw_price_B", "win_B", "activity_B", "abs_price_A", "activity_A",
)
BASE = ["source_code", "target_code", "metric", "comparison", "condition"]
SUMMARIES = ["segment", "horizon", "n_high", "n_low", "matched_cells"]
MEASURES = [
    f"{outcome}_{stat}"
    for outcome in OUTCOMES
    for stat in ("high", "low", "diff")
]
LABELS = {
    "price_B": "bps",
    "raw_price_B": "bps",
    "win_B": "pct",
    "activity_B": "",
    "abs_price_A": "bps",
    "activity_A": "",
}


def fields_with_units():
    return [
        f"{outcome}_{stat}" + (
            f"_{'pp' if outcome == 'win_B' and stat == 'diff' else LABELS[outcome]}"
            if LABELS[outcome] else ""
        )
        for outcome in OUTCOMES
        for stat in ("high", "low", "diff")
    ]


def parse_args():
    default_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=default_dir / "panel.csv")
    parser.add_argument("--out", type=Path, default=default_dir)
    parser.add_argument("--benchmark", default="000985")
    parser.add_argument("--industries", nargs="+")
    parser.add_argument("--figure", action="store_true")
    parser.add_argument("--split", default="2024-07-01")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--minimum-history", type=int, default=40)
    parser.add_argument("--minimum-cell", type=int, default=5)
    parser.add_argument("--case-minimum-group", type=int, default=40)
    return parser.parse_args()


def trailing_median(frame, args):
    return frame.shift(1).rolling(args.window, min_periods=args.minimum_history).median()


def load_panel(args):
    panel = pd.read_csv(args.panel, dtype={"code": str}, parse_dates=["date"])
    invalid_keys = panel["date"].isna() | panel["code"].isna()
    if invalid_keys.any() or panel.duplicated(["date", "code"]).any():
        raise ValueError("Panel has missing or nonunique date/code keys")
    benchmark_dates = pd.DatetimeIndex(
        panel.loc[panel["code"].eq(args.benchmark), "date"].sort_values()
    )
    if benchmark_dates.empty:
        raise ValueError(f"Benchmark {args.benchmark} is absent from the panel")
    codes = args.industries or sorted(
        code for code in panel["code"].unique() if code.startswith("801")
    )
    if len(codes) < 3 or len(codes) != len(set(codes)) or args.benchmark in codes:
        raise ValueError("The analysis requires a fixed, unique set of industry codes")
    keep_codes = [*codes, args.benchmark]
    data = panel.loc[panel["code"].isin(keep_codes)].set_index(["date", "code"])

    close = data["close"].unstack().reindex(index=benchmark_dates, columns=keep_codes)
    prev_close = data["prev_close"].unstack().reindex_like(close)
    prices = (close.where(close.gt(0)) / prev_close.where(prev_close.gt(0)) - 1)
    prices = prices.replace([np.inf, -np.inf], np.nan)
    amounts = data["amount"].unstack().reindex(index=benchmark_dates, columns=codes)
    amounts = amounts.where(np.isfinite(amounts) & amounts.gt(0))
    complete_amounts = amounts.notna().all(axis=1)
    amounts = amounts.where(complete_amounts, axis=0)
    sector_amount_sum = amounts.sum(axis=1, min_count=len(codes))
    share = amounts.div(sector_amount_sum, axis=0)
    raw = prices[codes]
    excess = raw.sub(prices[args.benchmark], axis=0)
    benchmark_amount = data["amount"].unstack().reindex(index=benchmark_dates)[args.benchmark]
    benchmark_amount = benchmark_amount.where(np.isfinite(benchmark_amount) & benchmark_amount.gt(0))
    complete_current = (
        prices.notna().all(axis=1) & complete_amounts & share.diff().notna().all(axis=1)
    )

    market_up = prices[args.benchmark].shift(1)
    # This is the fixed-sector sum, not an estimate of full A-share market turnover.
    market_active = (sector_amount_sum / trailing_median(sector_amount_sum, args)).shift(1)
    state = market_up.gt(0).astype(int) * 2 + market_active.gt(1).astype(int)
    state = state.where(market_up.notna() & market_active.notna())

    activity = {
        "own_amount": np.log(amounts / trailing_median(amounts, args)) * 100,
        "share_change": share.diff() * 100,
    }
    abs_excess = excess.abs()
    price_cutoff = trailing_median(abs_excess, args)
    price_strength = abs_excess.gt(price_cutoff).where(price_cutoff.notna())
    amount_strength = {
        name: frame.abs().gt(cutoff).where(cutoff.notna())
        for name, frame in activity.items()
        for cutoff in (trailing_median(frame.abs(), args),)
    }

    base = complete_current & complete_current.shift(-1, fill_value=False) & state.notna()
    base &= price_strength.notna().all(axis=1)
    for name, frame in activity.items():
        base &= (
            frame.notna().all(axis=1)
            & frame.shift(-1).notna().all(axis=1)
            & amount_strength[name].notna().all(axis=1)
        )
    if not base.any():
        raise ValueError("No common origin dates have current and next-session data and complete histories")

    aligned = lambda frame, horizon=0: frame.shift(-horizon).loc[base].to_numpy()
    price_outcomes = {
        horizon: (aligned(excess, horizon) * 10_000, aligned(raw, horizon) * 10_000)
        for horizon in (0, 1)
    }
    amount_outcomes = {
        name: {horizon: aligned(frame, horizon) for horizon in (0, 1)}
        for name, frame in activity.items()
    }

    date_index = benchmark_dates[base]
    all_dates = np.ones(len(date_index), dtype=bool)
    market_state = state.loc[base].astype(int).to_numpy()
    segments = {
        "all": all_dates,
        "early": date_index < pd.Timestamp(args.split),
        "late": date_index >= pd.Timestamp(args.split),
        **{name: market_state == index for index, name in STATE_NAMES.items()},
    }
    industry_to_benchmark_amount = sector_amount_sum.div(benchmark_amount).dropna()
    meta = {
        "benchmark": args.benchmark,
        "fixed_industries": codes,
        "input_calendar_n": len(benchmark_dates),
        "input_calendar_start": benchmark_dates.min().date().isoformat(),
        "input_calendar_end": benchmark_dates.max().date().isoformat(),
        "complete_same_day_n_before_warmup": int(complete_current.sum()),
        "invalid_price_dates": int((~prices.notna().all(axis=1)).sum()),
        "invalid_amount_dates": int((~complete_amounts).sum()),
        "sector_sum_to_benchmark_amount_min": float(industry_to_benchmark_amount.min()),
        "sector_sum_to_benchmark_amount_max": float(industry_to_benchmark_amount.max()),
        "sector_sum_to_benchmark_amount_above_1_days": int(industry_to_benchmark_amount.gt(1).sum()),
        "origin_start": date_index.min().date().isoformat(),
        "origin_end": date_index.max().date().isoformat(),
        "joint_origin_n": len(date_index),
        "segment_n": {key: int(mask.sum()) for key, mask in segments.items()},
        "segment_coverage": {
            key: ([date_index[mask].min().date().isoformat(),
                   date_index[mask].max().date().isoformat()] if mask.any() else [])
            for key, mask in segments.items()
        },
        "window": args.window,
        "minimum_history": args.minimum_history,
        "minimum_cell_each_side": args.minimum_cell,
        "split_date": args.split,
        "definitions": {
            "price": "close / prev_close - 1, less same-day benchmark simple return",
            "own_amount": "100 * ln(amount / own previous-window median amount)",
            "share_change": "daily change (percentage points) in amount / fixed-sector amount sum",
            "market_state": "previous-session benchmark return and the previous-session fixed-sector amount sum versus its trailing median",
            "price_magnitude": "absolute benchmark-excess return cutoff of prior window median",
            "activity_magnitude": "absolute activity cutoff of prior window median",
            "weights": "harmonic overlap per passed stratum, applied equally to both comparison groups and both horizons",
        },
    }
    return (
        codes, date_index, market_state, segments, price_outcomes, amount_outcomes,
        aligned(price_strength).astype(bool),
        {name: aligned(values).astype(bool) for name, values in amount_strength.items()},
        meta,
    )


def correlation_matrix(a, b):
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    norm = np.sqrt((a * a).sum(axis=0)[:, None] * (b * b).sum(axis=0)[None, :])
    return np.divide(a.T @ b, norm, out=np.full(norm.shape, np.nan), where=norm > 0)


def write_pair_correlations(path, codes, segments, price, amount):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source_code", "target_code", "metric", "family",
                         "segment", "horizon", "n", "correlation"])
        for segment, mask in segments.items():
            n = int(mask.sum())
            if n < 5:
                continue
            for horizon, (target_price, target_raw) in price.items():
                for metric, amount_by_horizon in amount.items():
                    families = (
                        ("price_price", price[0][0], target_price),
                        ("raw_price_raw_price", price[0][1], target_raw),
                        ("activity_activity", amount_by_horizon[0], amount_by_horizon[horizon]),
                        ("price_activity", price[0][0], amount_by_horizon[horizon]),
                        ("activity_price", amount_by_horizon[0], target_price),
                    )
                    for family, left, right in families:
                        cross = correlation_matrix(left[mask], right[mask])
                        writer.writerows(
                            (source, target, metric, family, segment, horizon, n,
                             round(float(cross[i, j]), 6))
                            for i, source in enumerate(codes)
                            for j, target in enumerate(codes)
                            if i != j and np.isfinite(cross[i, j])
                        )


def group_inputs(source_price, source_amount, price_large, amount_large):
    price_up, price_down = source_price > 0, source_price < 0
    amount_high = source_amount > 0
    price_bins = [(~price_large, "price_small"), (price_large, "price_large")]
    amount_bins = [
        (sign_mask & size_mask, f"activity_{sign}_{size}")
        for sign_mask, sign in ((~amount_high, "low"), (amount_high, "high"))
        for size_mask, size in ((~amount_large, "small"), (amount_large, "large"))
    ]
    for price_sign, condition in ((price_up, "source_price_up"), (price_down, "source_price_down")):
        strata = [(price_sign & size_mask, size) for size_mask, size in price_bins]
        yield "activity_given_price", condition, strata, amount_high, ~amount_high
    strata = [
        (amount_mask & size_mask, f"{amount_label}:{size}")
        for amount_mask, amount_label in amount_bins
        for size_mask, size in price_bins
    ]
    yield "price_given_activity", "match_activity_and_price_magnitude", strata, price_up, price_down


def matched_cells(strata, treated, control, market_state, segment_mask, minimum_cell):
    cells = []
    for state_i, state_name in STATE_NAMES.items():
        eligible = segment_mask & (market_state == state_i)
        for strata_mask, label in strata:
            group = eligible & strata_mask
            high, low = group & treated, group & control
            nh, nl = int(high.sum()), int(low.sum())
            if min(nh, nl) < minimum_cell:
                continue
            weight = 2 * nh * nl / (nh + nl)
            cells.append((high, low, nh, nl, weight, state_name, label))
    return cells


def group_means(mask, target_price, target_raw, target_activity, source_price, source_amount):
    n_target = target_price.shape[1]
    return np.stack((
        target_price[mask].mean(axis=0),
        target_raw[mask].mean(axis=0),
        (target_price[mask] > 0).mean(axis=0) * 100,
        target_activity[mask].mean(axis=0),
        np.full(n_target, np.abs(source_price[mask]).mean()),
        np.full(n_target, source_amount[mask].mean()),
    ), axis=1)


def pair_rows(codes, source_i, base, high, low):
    all_stats = np.stack((high, low, high - low), axis=2).reshape(len(codes), -1)
    return (
        (codes[source_i], target, *base, *np.round(all_stats[target_j], 6))
        for target_j, target in enumerate(codes) if target_j != source_i
    )


def write_conditions(out, codes, segments, market_state, price, activity, price_large, amount_large, args):
    with ExitStack() as stack:
        summary = csv.writer(stack.enter_context(gzip.open(
            out / "amount_conditions.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=3
        )))
        details = csv.writer(stack.enter_context(gzip.open(
            out / "amount_condition_strata.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=3
        )))
        summary.writerow([*BASE, *SUMMARIES, *fields_with_units()])
        details.writerow([*BASE, *SUMMARIES, "state", "stratum", "overlap_weight", *fields_with_units()])
        for i in range(len(codes)):
            source_price = price[0][0][:, i]
            for metric, amount_by_horizon in activity.items():
                source_amount = amount_by_horizon[0][:, i]
                conditions = group_inputs(
                    source_price, source_amount, price_large[:, i], amount_large[metric][:, i]
                )
                for comparison, condition, strata, treated, control in conditions:
                    for segment, segment_mask in segments.items():
                        cells = matched_cells(
                            strata, treated, control, market_state, segment_mask, args.minimum_cell,
                        )
                        if not cells:
                            continue
                        for horizon, (target_price, target_raw) in price.items():
                            measurements = []
                            target_activity = amount_by_horizon[horizon]
                            for high, low, nh, nl, weight, state_name, label in cells:
                                high_mean, low_mean = (
                                    group_means(mask, target_price, target_raw, target_activity,
                                                source_price, source_amount)
                                    for mask in (high, low)
                                )
                                measurements.append((high_mean, low_mean, weight))
                                if segment == "all":
                                    key = (
                                        metric, comparison, condition, segment, horizon, nh, nl, 1,
                                        state_name, label, round(weight, 6),
                                    )
                                    details.writerows(pair_rows(codes, i, key, high_mean, low_mean))
                            highs, lows, weights = zip(*measurements)
                            high_mean = np.average(highs, axis=0, weights=weights)
                            low_mean = np.average(lows, axis=0, weights=weights)
                            key = (
                                metric, comparison, condition, segment, horizon,
                                sum(cell[2] for cell in cells), sum(cell[3] for cell in cells), len(cells),
                            )
                            summary.writerows(pair_rows(codes, i, key, high_mean, low_mean))


def select_cases(out, args):
    contrasts = pd.read_csv(out / "amount_conditions.csv.gz",
                            dtype={"source_code": str, "target_code": str})
    full_periods = contrasts[contrasts["segment"].isin(["all", "early", "late"])].copy()
    full_periods = full_periods.loc[
        full_periods[["n_high", "n_low"]].min(axis=1) >= args.case_minimum_group
    ]
    keys = [*BASE, "horizon"]
    seen_in_each_period = full_periods.groupby(keys)["segment"].transform("size").eq(3)
    full_periods = full_periods.loc[seen_in_each_period]
    collected = []
    for ranking_metric in ("price_B_diff_bps", "activity_B_diff"):
        early = full_periods.loc[full_periods["segment"].eq("early")].copy()
        early["abs_early_gap"] = early[ranking_metric].abs()
        examples = early.sort_values(
            ["abs_early_gap", "source_code", "target_code"], ascending=[False, True, True]
        ).groupby(["metric", "comparison", "condition", "horizon"]).head(3)
        selected = (
            full_periods.merge(examples[[*keys, "abs_early_gap"]], on=keys, how="inner")
            .assign(case_ranked_on=ranking_metric)
        )
        collected.append(selected)
    cases = pd.concat(collected, ignore_index=True).sort_values(
        ["case_ranked_on", "metric", "comparison", "condition", "horizon",
         "abs_early_gap", "source_code", "target_code", "segment"],
        ascending=[True, True, True, True, True, False, True, True, True],
    )
    cases.to_csv(out / "amount_cases.csv", index=False)
    return len(contrasts), len(cases)


EXAMPLE_CASES = (
    ("801960", "801950", "own_amount", "price_given_activity",
     "match_activity_and_price_magnitude", 0),
    ("801030", "801760", "own_amount", "activity_given_price", "source_price_down", 1),
)


def write_example_origins(out, codes, dates, segments, market_state, price, activity,
                          price_large, amount_large, args):
    with gzip.open(out / "amount_example_origins.csv.gz", "wt",
                   encoding="utf-8", newline="", compresslevel=3) as file:
        writer = csv.writer(file)
        writer.writerow([*BASE, "segment", "horizon", "state", "stratum", "group",
                         "stratum_n_high", "stratum_n_low", "stratum_overlap_weight",
                         "origin_date"])
        written = 0
        for source, target, metric, comparison, condition, horizon in EXAMPLE_CASES:
            if source not in codes or target not in codes:
                continue
            i = codes.index(source)
            candidates = group_inputs(
                price[0][0][:, i], activity[metric][0][:, i],
                price_large[:, i], amount_large[metric][:, i],
            )
            _, _, strata, treated, control = next(
                entry for entry in candidates if entry[:2] == (comparison, condition)
            )
            for segment in ("all", "early", "late"):
                cells = matched_cells(
                    strata, treated, control, market_state, segments[segment], args.minimum_cell
                )
                for high, low, nh, nl, weight, state, stratum in cells:
                    for group, mask in (("high", high), ("low", low)):
                        writer.writerows(
                            (source, target, metric, comparison, condition, segment, horizon,
                             state, stratum, group, nh, nl, round(weight, 6), date.date().isoformat())
                            for date in dates[mask]
                        )
                        written += int(mask.sum())
    return written


def write_overview(out, args):
    contrasts = pd.read_csv(out / "amount_conditions.csv.gz",
                            dtype={"source_code": str, "target_code": str})
    keys = ["metric", "comparison", "condition", "horizon"]
    valid = contrasts.loc[
        contrasts["segment"].isin(["all", "early", "late"])
        & contrasts[["n_low", "n_high"]].min(axis=1).ge(args.case_minimum_group)
    ]
    rows = []
    for key, group in valid.groupby(keys):
        fields = {
            "price_B_diff_bps": "price_bps",
            "activity_B_diff": "activity",
            "win_B_diff_pp": "win_b_pp",
        }
        result = dict(zip(keys, key))
        for field, label in fields.items():
            wide = group.pivot(
                index=["source_code", "target_code"], columns="segment", values=field,
            ).reindex(columns=["all", "early", "late"]).dropna()
            result["pair_n"] = len(wide)
            result[f"median_abs_{label}"] = wide["all"].abs().median()
            result[f"same_sign_{label}_pct"] = (wide["early"] * wide["late"] > 0).mean() * 100
        rows.append(result)
    overview = pd.DataFrame(rows)
    overview.to_csv(out / "amount_overview.csv", index=False, float_format="%.6f")
    return overview


def write_figure(out, overview, meta, minimum_group):
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".mpl-cache"))
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    if overview.empty:
        return
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    available = [font for font in ("Microsoft YaHei", "SimHei", "Microsoft JhengHei")
                 if font in fonts]
    if not available:
        raise RuntimeError("A Chinese font is required to draw the turnover figure")
    plt.rcParams["font.family"] = available[0]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {0: "#08786f", 1: "#925124"}
    benchmarks = [
        ("own_amount", "activity_given_price", "source_price_up", "A 跑赢时比较自身放量"),
        ("own_amount", "activity_given_price", "source_price_down", "A 跑输时比较自身放量"),
        ("share_change", "activity_given_price", "source_price_up", "A 跑赢时比较份额升降"),
        ("share_change", "activity_given_price", "source_price_down", "A 跑输时比较份额升降"),
        ("own_amount", "price_given_activity", "match_activity_and_price_magnitude", "自身成交额相近时比较 A 跑赢跑输"),
        ("share_change", "price_given_activity", "match_activity_and_price_magnitude", "份额变动相近时比较 A 跑赢跑输"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True,
                             gridspec_kw={"width_ratios": [1.05, 0.95]})
    fig.patch.set_facecolor("#f8faf9")
    axis_labels = ("B 超额收益差的绝对值中位数（基点）", "两段方向一致的板块对占比（%）")
    axis_fields = ("median_abs_price_bps", "same_sign_price_bps_pct")
    ylabels = [definition[3] for definition in benchmarks]
    for axis, label, field in zip(axes, axis_labels, axis_fields):
        axis.set_facecolor("#f8faf9")
        axis.set_xlabel(label, fontsize=11)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dce4e1", linewidth=.8)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#bac8c5")
        axis.tick_params(axis="y", length=0)
        axis.tick_params(axis="x", labelsize=9, color="#bac8c5")
        axis.set_yticks(range(len(benchmarks)), labels=ylabels, fontsize=11)
        axis.set_xlim(0, 39) if field == axis_fields[0] else axis.set_xlim(40, 84)
        if field == axis_fields[1]:
            axis.axvline(50, color="#9aa6a4", linestyle="--", linewidth=.9, zorder=0)
        for i, (metric, comparison, condition, _) in enumerate(benchmarks):
            selected = overview.loc[
                overview["metric"].eq(metric)
                & overview["comparison"].eq(comparison)
                & overview["condition"].eq(condition)
            ]
            if len(selected) != 2:
                continue
            values = selected.set_index("horizon")[field]
            axis.plot([values[0], values[1]], [i, i], color="#b4c3bf", linewidth=1.5, zorder=2)
            for horizon, value in values.items():
                offset = 0.115 if horizon == 0 else -0.115
                axis.scatter(value, i + offset, color=colors[horizon],
                             marker="o" if horizon == 0 else "s", s=36, zorder=3)
                axis.annotate(f"{value:.1f}", (value, i + offset), textcoords="offset points",
                              xytext=(5, 0), va="center", color=colors[horizon], fontsize=8)
    axes[0].set_ylim(len(benchmarks) - .55, -.5)
    fig.text(.05, .94, "板块成交与价格的配对比较", fontsize=20, color="#162723")
    fig.text(.05, .87, "● 同日", fontsize=10, color=colors[0])
    fig.text(.135, .87, "■ 次日", fontsize=10, color=colors[1])
    coverage = f'{meta["origin_start"]} 至 {meta["origin_end"]}，{meta["joint_origin_n"]:,} 个起始交易日'
    fig.text(.05, .085, f"{coverage}，申万一级行业。", fontsize=9, color="#475b56")
    fig.text(.05, .038, f"按前一交易日市场状态与 A 的可比区间匹配。前后两段每组至少 {minimum_group} 日。",
             fontsize=9, color="#475b56")
    fig.subplots_adjust(left=.32, right=.96, bottom=.23, top=.8, wspace=.23)
    fig.savefig(out / "amount_overview.png", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    args = parse_args()
    if not 0 < args.minimum_history <= args.window or args.minimum_cell < 1:
        raise ValueError("Set a positive minimum history <= window and a positive cell size")
    args.out.mkdir(exist_ok=True, parents=True)
    (
        codes, dates, market_state, segments, price, amount,
        price_large, amount_large, meta,
    ) = load_panel(args)
    write_pair_correlations(args.out / "amount_pair_correlations.csv", codes, segments, price, amount)
    write_conditions(
        args.out, codes, segments, market_state, price, amount, price_large, amount_large, args,
    )
    meta["condition_rows"], meta["case_rows"] = select_cases(args.out, args)
    meta["example_origin_rows"] = write_example_origins(
        args.out, codes, dates, segments, market_state, price, amount,
        price_large, amount_large, args,
    )
    overview = write_overview(args.out, args)
    if args.figure:
        write_figure(args.out, overview, meta, args.case_minimum_group)
    with (args.out / "amount_scan_meta.json").open("w", encoding="utf-8") as file:
        json.dump(meta, file, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({key: meta[key] for key in (
        "joint_origin_n", "origin_start", "origin_end", "segment_n", "condition_rows", "case_rows"
    )}, indent=2))


if __name__ == "__main__":
    main()



