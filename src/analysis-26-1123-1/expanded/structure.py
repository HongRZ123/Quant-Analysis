"""Market and industry-group scan for the validated A-share index panel."""
import argparse
import json
import os
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

BROAD = "000985"
ALT = "000300"
SPLIT = pd.Timestamp("2024-07-01")
FIT_WINDOW = 120
FIT_MIN = 60
GROUP_CUT = 0.35
FONT = Path(os.environ.get("QUANT_CHINESE_FONT") or Path(os.environ.get("WINDIR", "")) / "Fonts" / "msyh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False


def rolling_adjustment(returns, market):
    history_cov = returns.rolling(FIT_WINDOW, min_periods=FIT_MIN).cov(market).shift()
    history_var = market.rolling(FIT_WINDOW, min_periods=FIT_MIN).var().shift().replace(0, np.nan)
    slope = history_cov.div(history_var, axis=0)
    means = returns.rolling(FIT_WINDOW, min_periods=FIT_MIN).mean().shift()
    market_mean = market.rolling(FIT_WINDOW, min_periods=FIT_MIN).mean().shift()
    return returns.sub(means).sub(slope.mul(market.sub(market_mean), axis=0))


def correlation_values(matrix):
    values = matrix.to_numpy()
    return values[np.triu_indices_from(values, k=1)]


def correlation_stats(frame):
    edges = correlation_values(frame.corr())
    return {
        "median_corr": float(np.nanmedian(edges)),
        "q10_corr": float(np.nanquantile(edges, 0.10)),
        "q90_corr": float(np.nanquantile(edges, 0.90)),
        "negative_share": float(np.nanmean(edges < 0)),
    }


def group_matrix(frame, cut):
    corr = frame.corr().fillna(0).clip(-1, 1)
    dist = np.sqrt(np.maximum(0, 2 * (1 - corr.to_numpy())))
    np.fill_diagonal(dist, 0)
    clusters = fcluster(linkage(squareform(dist, checks=False), method="average"), t=np.sqrt(2 * (1 - cut)), criterion="distance")
    grouped = {}
    for code, cluster in zip(frame.columns, clusters, strict=True):
        grouped.setdefault(cluster, []).append(code)
    ordered = sorted((sorted(codes) for codes in grouped.values()), key=lambda codes: (-len(codes), codes))
    return {f"G{i+1:02d}": codes for i, codes in enumerate(ordered)}


def grouped_edges(groups):
    return {tuple(sorted(pair)) for codes in groups.values() for pair in combinations(codes, 2)}


def assignment(groups):
    return {code: label for label, codes in groups.items() for code in codes}


def calendar_labels(idx):
    return pd.Series([f"{d.year}H{1 if d.month <= 6 else 2}" for d in idx], index=idx)


def baseline_calendar(market):
    log_market = np.log1p(market)
    trend = log_market.rolling(20, min_periods=20).sum().shift()
    prior_volatility = market.rolling(20, min_periods=20).std().shift()
    past_vol_median = prior_volatility.rolling(252, min_periods=120).median().shift()
    result = pd.DataFrame({"prior_trend_20d": trend, "prior_vol_20d": prior_volatility, "past_vol_threshold": past_vol_median})
    result["trend_state"] = np.where(trend.notna(), np.where(trend >= 0, "up", "down"), "unknown")
    result["vol_state"] = np.where(past_vol_median.notna(), np.where(prior_volatility > past_vol_median, "high", "normal"), "unknown")
    return result


def horizon_samples(raw, residual, market, days):
    frame = pd.concat({"raw": raw, "adjusted": residual}, axis=1)
    frame[("meta", "market")] = market
    if days == 1:
        usable = frame.dropna()
        first = pd.Series(usable.index, index=usable.index)
        return usable["raw"], usable["adjusted"], first
    dates = frame.index
    blocks = np.arange(len(frame)) // days
    entries = []
    for _, block in frame.groupby(blocks, sort=True):
        if len(block) != days or block.isna().to_numpy().any():
            continue
        price = np.expm1(np.log1p(block["raw"]).sum())
        adjust = block["adjusted"].sum()
        stacked = pd.concat({"raw": price, "adjusted": adjust})
        entries.append((block.index[0], block.index[-1], stacked))
    stacked = pd.DataFrame([v for _, _, v in entries], index=pd.DatetimeIndex([e for _, e, _ in entries]))
    if stacked.empty:
        return raw.iloc[:0], residual.iloc[:0], pd.Series(dtype="datetime64[ns]")
    return stacked["raw"], stacked["adjusted"], pd.Series([s for s, _, _ in entries], index=stacked.index)


def pair_rows(matrix, horizon, basis, slice_type, label, n):
    return [
        {"slice_type": slice_type, "slice": label, "horizon_days": horizon, "basis": basis, "code_a": a, "code_b": b, "correlation": matrix.loc[a, b], "n": n}
        for a, b in combinations(matrix.columns, 2)
    ]


def market_overview(raw, adjusted, market, states):
    daily = states.join(market.rename("broad_return"))
    daily["price_n"] = raw.notna().sum(axis=1)
    daily["adjusted_n"] = adjusted.notna().sum(axis=1)
    daily["up_share"] = (raw.gt(0).sum(axis=1) / daily["price_n"].replace(0, np.nan))
    daily["down_share"] = (raw.lt(0).sum(axis=1) / daily["price_n"].replace(0, np.nan))
    daily["raw_iqr"] = raw.quantile(0.75, axis=1) - raw.quantile(0.25, axis=1)
    daily["adjusted_iqr"] = adjusted.quantile(0.75, axis=1) - adjusted.quantile(0.25, axis=1)
    absolute = adjusted.abs()
    daily["top3_absolute_adjusted_share"] = absolute.apply(lambda row: row.nlargest(3).sum(), axis=1).div(absolute.sum(axis=1).replace(0, np.nan))
    trailing_std = adjusted.rolling(60, min_periods=40).std().shift()
    standardized = adjusted.div(trailing_std.replace(0, np.nan))
    daily["adjusted_2sd_share"] = standardized.abs().ge(2).sum(axis=1) / standardized.notna().sum(axis=1).replace(0, np.nan)
    daily["adjusted_abs_median"] = adjusted.abs().median(axis=1)
    daily["market_state"] = daily["trend_state"] + "_" + daily["vol_state"]
    for end_idx in range(59, len(raw)):
        left = raw.iloc[end_idx-59:end_idx+1]
        right = adjusted.iloc[end_idx-59:end_idx+1]
        complete = left.notna().all(axis=1) & right.notna().all(axis=1)
        if complete.sum() < 45:
            continue
        date = raw.index[end_idx]
        daily.loc[date, "rolling_raw_median_corr"] = correlation_stats(left.loc[complete])["median_corr"]
        daily.loc[date, "rolling_adjusted_median_corr"] = correlation_stats(right.loc[complete])["median_corr"]
    return daily.reindex(raw.index)


def market_cases(daily, raw, adjusted, names):
    cases = []
    observed = daily[daily["price_n"].eq(len(raw.columns)) & daily["adjusted_n"].eq(len(raw.columns))].copy()
    flat = observed["broad_return"].abs().le(observed["broad_return"].abs().median())
    widespread = observed[["up_share", "down_share"]].max(axis=1).ge(0.9)
    meaningful = observed["adjusted_abs_median"].ge(observed["adjusted_abs_median"].median())
    candidates = {
        "market_shock": (observed.loc[widespread, "broad_return"].abs(), "全市场同向"),
        "dispersion_on_flat_market": (observed.loc[flat, "adjusted_iqr"], "宽基小幅、行业分化"),
        "concentrated_adjusted_shock": (observed.loc[meaningful, "top3_absolute_adjusted_share"], "调整后波动集中"),
    }
    for kind, (measure, description) in candidates.items():
        for date, value in measure.nlargest(2).items():
            record = observed.loc[date]
            top = adjusted.loc[date].abs().nlargest(3).index
            cases.append({
                "kind": kind,
                "date": date.date().isoformat(),
                "description": description,
                "broad_return": record["broad_return"],
                "up_share": record["up_share"],
                "down_share": record["down_share"],
                "raw_iqr": record["raw_iqr"],
                "adjusted_iqr": record["adjusted_iqr"],
                "top3_absolute_adjusted_share": record["top3_absolute_adjusted_share"],
                "selected_measure": value,
                "top_industries": " / ".join(f"{names[c]}({raw.loc[date, c]:+.2%}/{adjusted.loc[date, c]:+.2%})" for c in top),
            })
    return cases


def group_details(groups, block, names, location, basis, cut, anchor_groups):
    membership, diagnostics = [], []
    matrix = block.corr()
    anchor_map = assignment(anchor_groups)
    for label, members in groups.items():
        other = [c for c in block.columns if c not in members]
        within = correlation_values(matrix.loc[members, members])
        outer = matrix.loc[members, other].to_numpy().ravel()
        anchor_counts = pd.Series([anchor_map[c] for c in members]).value_counts()
        dominant_anchor = sorted(anchor_counts[anchor_counts.eq(anchor_counts.max())].index)[0]
        diagnostics.append({
            "period": location, "basis": basis, "cut": cut, "group_id": label, "group_size": len(members), "n": len(block),
            "within_mean_corr": float(within.mean()) if within.size else np.nan,
            "outside_mean_corr": float(outer.mean()) if outer.size else np.nan,
            "members": " / ".join(names[c] for c in members),
        })
        membership.extend({
            "period": location, "basis": basis, "cut": cut, "code": c, "name": names[c], "group_id": label, "group_size": len(members), "anchor_group": anchor_map[c], "dominant_anchor": dominant_anchor, "dominant_anchor_share": float(anchor_counts.loc[dominant_anchor] / len(members)), "n": len(block),
        } for c in members)
    return membership, diagnostics


def same_direction(series, positive):
    return series.gt(0).mean() if positive else series.lt(0).mean()


def group_examples(group_periods, adjusted, raw, daily, names):
    cases = []
    block_labels = list(group_periods)
    for current, next_label in zip(block_labels, block_labels[1:]):
        current_groups, current_idx = group_periods[current]
        _, target_idx = group_periods[next_label]
        if len(current_idx) < 60 or len(target_idx) < 40:
            continue
        cols = {label: codes for label, codes in current_groups.items() if len(codes) >= 3}
        if len(cols) < 2:
            continue
        subset = adjusted.loc[target_idx]
        for group_a, group_b in combinations(cols, 2):
            first, second = cols[group_a], cols[group_b]
            leader = subset[first].mean(axis=1)
            laggard = subset[second].mean(axis=1)
            opposite = ((leader > 0) & (laggard < 0) & subset[first].gt(0).mean(axis=1).ge(2/3) & subset[second].lt(0).mean(axis=1).ge(2/3)) | ((leader < 0) & (laggard > 0) & subset[first].lt(0).mean(axis=1).ge(2/3) & subset[second].gt(0).mean(axis=1).ge(2/3))
            spreads = (leader - laggard).abs().loc[opposite]
            if not spreads.empty:
                date = spreads.idxmax()
                cases.append({
                    "kind": "fixed_group_opposition",
                    "date": date.date().isoformat(), "defined_in": current, "observed_in": next_label,
                    "group_a": " / ".join(names[c] for c in first), "group_b": " / ".join(names[c] for c in second),
                    "group_a_adjusted": leader.loc[date], "group_b_adjusted": laggard.loc[date],
                    "group_a_raw": raw.loc[date, first].mean(), "group_b_raw": raw.loc[date, second].mean(),
                    "group_a_participation": same_direction(subset.loc[date, first], leader.loc[date] > 0),
                    "group_b_participation": same_direction(subset.loc[date, second], laggard.loc[date] > 0),
                    "broad_return": daily.loc[date, "broad_return"], "selected_measure": spreads.loc[date],
                    "n": int(opposite.sum()), "eligible_n": len(leader),
                })
        for label, members in cols.items():
            lag = adjusted.loc[target_idx, members].rolling(5, min_periods=5).sum().shift(5)
            contemporary = adjusted.loc[target_idx, members].rolling(5, min_periods=5).sum()
            historical_raw = raw.loc[target_idx, members].rolling(5, min_periods=5).sum().shift(5)
            contemporary_raw = raw.loc[target_idx, members].rolling(5, min_periods=5).sum()
            prior_ret, next_ret = lag.mean(axis=1), contemporary.mean(axis=1)
            prior_sign = np.where(prior_ret > 0, lag.gt(0).mean(axis=1), lag.lt(0).mean(axis=1))
            next_sign = np.where(next_ret > 0, contemporary.gt(0).mean(axis=1), contemporary.lt(0).mean(axis=1))
            flip = (prior_ret * next_ret < 0) & (prior_sign >= 2/3) & (next_sign >= 2/3)
            strength = pd.concat([prior_ret.abs(), next_ret.abs()], axis=1).min(axis=1).loc[flip]
            if not strength.empty:
                date = strength.idxmax()
                pos = target_idx.get_loc(date)
                cases.append({
                    "kind": "fixed_group_reversal", "date": date.date().isoformat(),
                    "date_start": target_idx[pos-9].date().isoformat(), "defined_in": current, "observed_in": next_label,
                    "group_a": " / ".join(names[c] for c in members),
                    "group_a_adjusted": prior_ret.loc[date], "group_b_adjusted": next_ret.loc[date],
                    "group_a_raw": historical_raw.loc[date].mean(), "group_b_raw": contemporary_raw.loc[date].mean(),
                    "group_a_participation": float(prior_sign[pos]), "group_b_participation": float(next_sign[pos]),
                    "broad_return": daily.loc[target_idx[pos-9:pos+1], "broad_return"].sum(), "selected_measure": strength.loc[date],
                    "n": int(flip.sum()), "eligible_n": int((prior_ret.notna() & next_ret.notna()).sum()),
                })
    return cases


def format_pct(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def plot_market(daily, out_dir, cases):
    dates = daily.index
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(13, 9), constrained_layout=True)
    axis = axes[0]
    axis.plot(dates, (1 + daily["broad_return"].fillna(0)).cumprod(), color="#345678", lw=1.4)
    axis.set_ylabel("宽基累计净值")
    axis.set_title("市场入口  /  涨跌广度、行业分化和同期共振")
    axis = axes[1]
    axis.plot(dates, daily["up_share"].rolling(10, min_periods=5).mean(), color="#077d75", lw=1)
    axis.axhline(0.5, color="#777777", lw=.5)
    axis.set_ylabel("上涨行业占比\n10日均值")
    format_pct(axis)
    axis = axes[2]
    axis.plot(dates, daily["raw_iqr"].rolling(15, min_periods=5).median(), label="原始收益", color="#355979", lw=1.2)
    axis.plot(dates, daily["adjusted_iqr"].rolling(15, min_periods=5).median(), label="宽基调整后", color="#c16a35", lw=1)
    axis.set_ylabel("行业收益四分位距\n15日中位数")
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
    axis.legend(loc="upper left", frameon=False, ncol=2)
    axis = axes[3]
    axis.plot(dates, daily["rolling_raw_median_corr"], label="原始收益", color="#355979", lw=1.2)
    axis.plot(dates, daily["rolling_adjusted_median_corr"], label="宽基调整后", color="#c16a35", lw=1)
    axis.axhline(0, color="#777777", lw=.5)
    axis.set_ylabel("行业对相关中位数\n60日滚动")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    for kind, color in [("market_shock", "#7c2529"), ("dispersion_on_flat_market", "#216d64"), ("concentrated_adjusted_shock", "#80632e")]:
        matching = [row for row in cases if row["kind"] == kind]
        if matching:
            date = pd.Timestamp(matching[0]["date"])
            for ax in axes:
                ax.axvline(date, color=color, lw=.7, alpha=.5, ls="--")
    fig.savefig(out_dir / "structure_market.png", dpi=145, facecolor="white")
    plt.close(fig)


def plot_matrix(raw, adjusted, names, anchors, out_dir):
    order = [code for members in anchors.values() for code in members]
    labels = [names[c] for c in order]
    fig, axes = plt.subplots(1, 2, figsize=(15, 8), layout="constrained")
    for ax, series, title in [(axes[0], raw, "原始收益"), (axes[1], adjusted, "剔除宽基共振后")]:
        matrix = series.loc[:, order].corr()
        im = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
        ax.set_title(f"{title}  /  {len(series):,} 日")
        ax.set_xticks(range(len(order)), labels, rotation=55, ha="right", fontsize=7)
        ax.set_yticks(range(len(order)), labels, fontsize=7)
        running = 0
        for group in list(anchors.values())[:-1]:
            running += len(group)
            ax.axhline(running-.5, color="white", alpha=.6, lw=.6)
            ax.axvline(running-.5, color="white", alpha=.6, lw=.6)
    fig.colorbar(im, ax=axes.tolist(), shrink=.73, label="同日收益相关系数")
    fig.suptitle("行业关系矩阵  /  同样本、同行业排列")
    fig.savefig(out_dir / "structure_matrix.png", dpi=155, facecolor="white")
    plt.close(fig)


def plot_group_shifts(membership, changes, anchors, names, out_dir):
    order = [code for members in anchors.values() for code in members]
    rows = membership[(membership["basis"].eq("adjusted")) & membership["cut"].eq(GROUP_CUT) & ~membership["period"].eq("all")]
    periods = sorted(rows["period"].unique())
    if not periods:
        return
    color = plt.get_cmap("tab20")
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), gridspec_kw={"height_ratios":[3, 1]}, layout="constrained")
    ax = axes[0]
    for y, period in enumerate(periods):
        detail = rows[rows["period"].eq(period)].set_index("code").loc[order]
        for x, entry in enumerate(detail.itertuples()):
            tint = color((int(entry.dominant_anchor[1:])-1) % 20) if entry.group_size > 1 else "#eeeeee"
            ax.add_patch(plt.Rectangle((x-.5, y-.5), 1, 1, facecolor=tint, edgecolor="white", lw=.65))
            if entry.group_size > 1:
                ax.text(x, y, entry.group_id[1:], ha="center", va="center", fontsize=6)
    ax.set_xlim(-.5, len(order)-.5)
    ax.set_ylim(len(periods)-.5, -.5)
    ax.set_xticks(range(len(order)), [names[c] for c in order], rotation=48, ha="right", fontsize=8)
    ax.set_yticks(range(len(periods)), periods)
    ax.set_title("分期行业群组  /  色系对应全样本归属，数字对应各期群组")
    ax = axes[1]
    for basis, label, tint in [("raw", "原始", "#355979"), ("adjusted", "宽基调整", "#c16a35")]:
        series = changes[changes["basis"].eq(basis)].set_index("period_to")
        seq = [series.loc[p, "pair_jaccard"] if p in series.index else np.nan for p in periods]
        ax.plot(periods, seq, marker="o", color=tint, label=label)
    ax.set_ylabel("同组行业对重叠")
    ax.set_ylim(0, 1.05)
    format_pct(ax)
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(out_dir / "structure_groups.png", dpi=145, facecolor="white")
    plt.close(fig)


def save_table(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.9g")


def run(panel_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(panel_path, dtype={"code": str}, parse_dates=["date"])
    if panel.duplicated(["date", "code"]).any():
        raise ValueError("Duplicate index dates in source panel")
    names = panel.drop_duplicates("code").set_index("code")["name"].to_dict()
    usable = panel["close"].gt(0) & panel["prev_close"].gt(0)
    panel["return"] = panel["close"].div(panel["prev_close"]).sub(1).where(usable)
    wide = panel.pivot(index="date", columns="code", values="return").sort_index()
    raw = wide[[c for c in wide.columns if c.startswith("801")]]
    market = wide[BROAD]
    adjusted = rolling_adjustment(raw, market)
    adjusted_alt = rolling_adjustment(raw, wide[ALT]) if ALT in wide else None
    states = baseline_calendar(market)
    daily = market_overview(raw, adjusted, market, states)
    cases = market_cases(daily, raw, adjusted, names)
    save_table(daily.reset_index(names="date"), output_dir / "structure_market_daily.csv")
    market_dates = market.index[market.notna()]
    full_raw = raw.dropna().loc[lambda x: x.index.intersection(market_dates)]
    matched = raw.notna().all(axis=1) & adjusted.notna().all(axis=1) & market.notna()
    trimmed = market.loc[matched].abs().nlargest(5).index
    all_groups = group_matrix(adjusted.loc[matched], GROUP_CUT)
    slice_rows, pairs, assignments, group_stats, group_changes = [], [], [], [], []
    local_groups = {}
    label_calendar = calendar_labels(raw.index)

    for days in (1, 5, 21):
        observed_raw, observed_adjust, first = horizon_samples(raw, adjusted, market, days)
        if len(first) == 0:
            continue
        observed_states = states.reindex(observed_raw.index)
        slicers = [
            ("full", "all", pd.Series(True, index=first.index)),
            ("fixed_half", "early", pd.Series(first.index < SPLIT, index=first.index)),
            ("fixed_half", "late", first.ge(SPLIT)),
        ]
        if days == 1:
            for label in ["up", "down"]:
                slicers.append(("prior_trend", label, observed_states["trend_state"].eq(label)))
            for label in ["high", "normal"]:
                slicers.append(("prior_vol", label, observed_states["vol_state"].eq(label)))
            for label in sorted(label_calendar.unique()):
                slicers.append(("calendar_half_year", label, label_calendar.reindex(first.index).eq(label)))
        minima = {1:45, 5:20, 21:14}
        for slice_type, label, mask in slicers:
            slice_raw, slice_adj = observed_raw.loc[mask], observed_adjust.loc[mask]
            if slice_raw.empty:
                continue
            tested = len(slice_raw) >= minima[days]
            entry = {
                "slice_type": slice_type, "slice": label, "horizon_days": days, "n": len(slice_raw),
                "date_start": first.loc[mask].min().date().isoformat(), "date_end": slice_raw.index.max().date().isoformat(),
                "complete_first_and_last_dates": True, "correlation_reported": tested,
            }
            if tested:
                for basis, frame in [("raw", slice_raw), ("adjusted", slice_adj)]:
                    entry.update({f"{basis}_{k}": v for k, v in correlation_stats(frame).items()})
                    pairs.extend(pair_rows(frame.corr(), days, basis, slice_type, label, len(frame)))
            slice_rows.append(entry)
            if days != 1 or slice_type not in ("full", "calendar_half_year") or len(slice_raw) < 60:
                continue
            for basis, frame in [("raw", slice_raw), ("adjusted", slice_adj)]:
                for cut in (0.25, GROUP_CUT, 0.45):
                    groups = group_matrix(frame, cut)
                    membership, diagnostics = group_details(groups, frame, names, label, basis, cut, all_groups)
                    assignments.extend(membership)
                    group_stats.extend(diagnostics)
                    if cut == GROUP_CUT and label != "all":
                        local_groups.setdefault(basis, {})[label] = (groups, frame.index)

    for basis, periods in local_groups.items():
        for prior, current in zip(periods, list(periods)[1:]):
            before, idx_before = periods[prior]
            after, idx_after = periods[current]
            before_edges, after_edges = grouped_edges(before), grouped_edges(after)
            combined = before_edges | after_edges
            group_changes.append({
                "basis": basis, "period_from": prior, "period_to": current, "n_days_from": len(idx_before), "n_days_to": len(idx_after),
                "n_pairs_prior": len(before_edges), "n_pairs_current": len(after_edges), "n_pairs_persisting": len(before_edges & after_edges),
                "n_pairs_new": len(after_edges - before_edges), "n_pairs_lost": len(before_edges - after_edges),
                "pair_jaccard": len(before_edges & after_edges) / len(combined) if combined else np.nan,
            })
    cases.extend(group_examples(local_groups.get("adjusted", {}), adjusted, raw, daily, names))

    sensitivity = {
        "price_days": len(full_raw),
        "price_start": full_raw.index.min().date().isoformat(),
        "price_end": full_raw.index.max().date().isoformat(),
        "adjustment_days": int(matched.sum()),
        "adjustment_start": raw.index[matched].min().date().isoformat(),
        "adjustment_end": raw.index[matched].max().date().isoformat(),
        "matched_full_raw": correlation_stats(raw.loc[matched]),
        "full_untrimmed_raw": correlation_stats(full_raw),
        "matched_full_adjusted": correlation_stats(adjusted.loc[matched]),
        "trimmed_largest_market_days": [d.date().isoformat() for d in trimmed],
        "trimmed_raw": correlation_stats(raw.loc[matched].drop(index=trimmed)),
        "trimmed_adjusted": correlation_stats(adjusted.loc[matched].drop(index=trimmed)),
        "anchors": {k: [names[c] for c in v] for k, v in all_groups.items()},
    }
    if adjusted_alt is not None:
        same_dates = matched & adjusted_alt.notna().all(axis=1)
        sensitivity["alternative_benchmark"] = {
            "code": ALT, "n": int(same_dates.sum()),
            "raw": correlation_stats(raw.loc[same_dates]), "main": correlation_stats(adjusted.loc[same_dates]),
            "alternative": correlation_stats(adjusted_alt.loc[same_dates]),
        }
        pairs.extend(pair_rows(adjusted_alt.loc[same_dates].corr(), 1, "adjusted_000300", "benchmark_sensitivity", "main_and_alt_matched", int(same_dates.sum())))

    for label, mask in {"all": matched, "early": matched & (raw.index < SPLIT), "late": matched & (raw.index >= SPLIT)}.items():
        for a, b in combinations(raw.columns, 2):
            peer_mean = raw.drop(columns=[a,b]).mean(axis=1, skipna=False)
            contrast = rolling_adjustment(raw[[a,b]], peer_mean).loc[mask].dropna()
            pairs.append({
                "slice_type": "peer_benchmark_sensitivity", "slice": label, "horizon_days": 1,
                "basis": "adjusted_excluding_both", "code_a": a, "code_b": b,
                "correlation": contrast[a].corr(contrast[b]) if len(contrast) >= 45 else np.nan, "n": len(contrast),
            })
        edges = pd.DataFrame([r for r in pairs if r["slice_type"] == "peer_benchmark_sensitivity" and r["slice"] == label])
        sensitivity[f"peer_excluding_both_{label}"] = {
            "median_corr": float(edges["correlation"].median()), "negative_share": float(edges["correlation"].lt(0).mean()),
            "pairs": len(edges), "n_min": int(edges["n"].min()), "n_max": int(edges["n"].max()),
        }

    slice_frame = pd.DataFrame(slice_rows)
    membership_frame = pd.DataFrame(assignments)
    changes_frame = pd.DataFrame(group_changes)
    cases_frame = pd.DataFrame(cases)
    save_table(slice_frame, output_dir / "structure_slices.csv")
    save_table(pd.DataFrame(pairs), output_dir / "structure_pairs.csv")
    save_table(membership_frame, output_dir / "structure_groups.csv")
    save_table(pd.DataFrame(group_stats), output_dir / "structure_group_diagnostics.csv")
    save_table(changes_frame, output_dir / "structure_group_changes.csv")
    save_table(cases_frame, output_dir / "structure_cases.csv")
    with (output_dir / "structure_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(sensitivity, stream, indent=2, ensure_ascii=False)
    plot_market(daily, output_dir, cases)
    plot_matrix(raw.loc[matched], adjusted.loc[matched], names, all_groups, output_dir)
    plot_group_shifts(membership_frame, changes_frame, all_groups, names, output_dir)
    print(json.dumps(sensitivity, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=Path(__file__).parent / "panel.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "evidence")
    args = parser.parse_args()
    run(args.panel, args.out)
