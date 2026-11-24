from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HISTORY = 120
RANK_HORIZONS = (1, 5, 20)
LAG_HORIZONS = {
    "daily_1": (1, False),
    "daily_2": (2, False),
    "daily_5": (5, False),
    "daily_10": (10, False),
    "cumulative_5": (5, True),
}
RANK_COUNT = 6
SEED = 20261123


def write_table(frame: pd.DataFrame, output: Path, name: str) -> None:
    frame.to_csv(output / name, index=False, encoding="utf-8-sig", float_format="%.8f")


def load_panel(path: Path, benchmark: str) -> tuple[pd.Series, pd.DataFrame, dict[str, str]]:
    panel = pd.read_csv(path, dtype={"code": str}, parse_dates=["date"])
    panel["code"] = panel["code"].str.extract(r"^(\d+)")[0].str.zfill(6)
    if panel.duplicated(["date", "code"]).any():
        raise ValueError("Duplicate date and code in price panel.")
    industry = panel.loc[panel["code"].str.fullmatch(r"801\d{3}", na=False), "code"].unique()
    if len(industry) != 31:
        raise ValueError(f"Expected exactly 31 SW primary industries, got {len(industry)}.")
    panel["close"] = pd.to_numeric(panel["close"], errors="coerce")
    panel["prev_close"] = pd.to_numeric(panel["prev_close"], errors="coerce")
    valid_prices = (panel["close"] > 0) & (panel["prev_close"] > 0)
    panel["return"] = panel["close"].div(panel["prev_close"]).sub(1).where(valid_prices)
    names = (
        panel.loc[panel["code"].isin(industry)]
        .dropna(subset=["name"])
        .sort_values("date")
        .drop_duplicates("code", keep="last")
        .set_index("code")["name"]
        .to_dict()
    )
    dates = pd.DatetimeIndex(panel.loc[panel["code"].eq(benchmark), "date"]).sort_values()
    if len(dates) == 0:
        raise ValueError(f"No benchmark rows for {benchmark}.")
    returns = panel.pivot(index="date", columns="code", values="return").reindex(dates)
    return returns[benchmark], returns[sorted(industry)], names


def industry_metrics(
    returns: pd.DataFrame, market: pd.Series, names: dict[str, str], output: Path
) -> None:
    prior_market_vol = market.rolling(20).std().shift(1)
    cutoff = prior_market_vol.rolling(HISTORY).quantile(0.70).shift(1)
    states = {
        "up_market": market.gt(0),
        "down_market": market.lt(0),
        "prior_high_vol": prior_market_vol.gt(cutoff) & cutoff.notna(),
        "prior_other_vol": prior_market_vol.le(cutoff) & cutoff.notna(),
    }
    result = []
    for code in returns:
        sector = returns[code].where(market.notna()).dropna()
        row = {
            "code": code,
            "name": names.get(code, code),
            "n": len(sector),
            "mean_pct": sector.mean() * 100,
            "median_pct": sector.median() * 100,
            "vol_pct": sector.std() * 100,
            "q05_pct": sector.quantile(0.05) * 100,
            "q95_pct": sector.quantile(0.95) * 100,
        }
        for state, where in states.items():
            observations = sector.loc[where.reindex(sector.index)]
            broad = market.loc[observations.index]
            row[f"{state}_n"] = len(observations)
            row[f"{state}_mean_pct"] = observations.mean() * 100
            row[f"{state}_vol_pct"] = observations.std() * 100
            row[f"{state}_beta"] = observations.cov(broad) / broad.var()
        result.append(row)
    write_table(pd.DataFrame(result), output, "temporal_industry.csv")


def compound(returns: pd.Series | pd.DataFrame, days: int) -> pd.Series | pd.DataFrame:
    return np.expm1(np.log1p(returns).rolling(days).sum())


def periods(index: pd.DatetimeIndex, split: pd.Timestamp) -> dict[str, np.ndarray]:
    return {
        "full": np.ones(len(index), dtype=bool),
        "early": np.asarray(index < split),
        "late": np.asarray(index >= split),
    }


def rank_persistence(
    excess_by_horizon: dict[int, pd.DataFrame], split: pd.Timestamp, output: Path
) -> None:
    rows = []
    for horizon, excess in excess_by_horizon.items():
        # method=min plus a strict count drops a date with a boundary tie only if it changes membership size.
        rank = excess.rank(axis=1, ascending=False, method="min")
        reverse_rank = excess.rank(axis=1, ascending=True, method="min")
        top = rank.le(RANK_COUNT)
        bottom = reverse_rank.le(RANK_COUNT)
        valid = excess.notna().all(axis=1)
        valid &= top.sum(axis=1).eq(RANK_COUNT) & bottom.sum(axis=1).eq(RANK_COUNT)
        eval_periods = periods(excess.index, split)
        positions = np.arange(len(excess))
        for name, in_period in eval_periods.items():
            period = pd.Series(in_period, index=excess.index)
            # Keep both non-overlapping return windows entirely within the requested calendar split.
            in_same_period = period & period.shift(horizon - 1, fill_value=False)
            in_same_period &= period.shift(-horizon, fill_value=False)
            eligible = in_same_period & valid & valid.shift(-horizon, fill_value=False)
            for phase in range(horizon):
                select = eligible & (positions % horizon == phase)
                current_top = top.loc[select].to_numpy()
                next_top = top.shift(-horizon, fill_value=False).loc[select].to_numpy()
                next_bottom = bottom.shift(-horizon, fill_value=False).loc[select].to_numpy()
                if not len(current_top):
                    continue
                intersection = np.sum(current_top & next_top, axis=1)
                top_to_bottom = np.sum(current_top & next_bottom, axis=1)
                empirical_overlap = current_top.mean(axis=0) @ next_top.mean(axis=0) / RANK_COUNT
                empirical_bottom = current_top.mean(axis=0) @ next_bottom.mean(axis=0) / RANK_COUNT
                rows.append({
                    "horizon": horizon,
                    "period": name,
                    "phase": phase,
                    "n_intervals": len(current_top),
                    "n_sectors": excess.shape[1],
                    "top_k": RANK_COUNT,
                    "random_equal_pct": 100 * RANK_COUNT / excess.shape[1],
                    "random_empirical_pct": 100 * empirical_overlap,
                    "random_empirical_bottom_pct": 100 * empirical_bottom,
                    "top_remain_pct": 100 * intersection.mean() / RANK_COUNT,
                    "top_to_bottom_pct": 100 * top_to_bottom.mean() / RANK_COUNT,
                    "jaccard_mean": np.mean(intersection / (2 * RANK_COUNT - intersection)),
                })
    all_phases = pd.DataFrame(rows)
    primary = all_phases.loc[all_phases["phase"].eq(0)].copy()
    phase_spread = all_phases.groupby(["horizon", "period"], sort=False)["top_remain_pct"].agg(
        phase_min_top_remain_pct="min",
        phase_max_top_remain_pct="max",
    )
    primary = primary.join(phase_spread, on=["horizon", "period"]).drop(columns="phase")
    write_table(primary, output, "temporal_rank_persistence.csv")


def historical_midrank(window: np.ndarray) -> float:
    history, current = window[:-1], window[-1]
    return (np.count_nonzero(history < current) + 0.5 * np.count_nonzero(history == current)) / len(history)


def strength_cases(
    excess_by_horizon: dict[int, pd.DataFrame], names: dict[str, str], output: Path
) -> None:
    cases = []
    for horizon, excess in excess_by_horizon.items():
        percentiles = excess.rolling(HISTORY + 1).apply(historical_midrank, raw=True)
        candidates = []
        for date in excess.index:
            pp = excess.loc[date] * 100
            historical = percentiles.loc[date] * 100
            larger = pp.loc[pp.gt(0) & historical.lt(85)]
            rarer = pp.loc[pp.gt(0) & historical.ge(95)]
            if larger.empty or rarer.empty:
                continue
            left = larger.idxmax()
            right = rarer.idxmin()
            if pp[left] > pp[right] and historical[right] - historical[left] >= 15:
                candidates.append((float(pp[left] - pp[right]), date, left, right))
        chosen_dates: list[pd.Timestamp] = []
        for _, date, left, right in sorted(candidates, reverse=True):
            if any(abs((date - earlier).days) < 30 for earlier in chosen_dates):
                continue
            chosen_dates.append(date)
            cases.append({
                "horizon": horizon,
                "date": date.strftime("%Y-%m-%d"),
                "larger_code": left,
                "larger_name": names.get(left, left),
                "larger_excess_pp": excess.loc[date, left] * 100,
                "larger_history_pct": percentiles.loc[date, left] * 100,
                "rarer_code": right,
                "rarer_name": names.get(right, right),
                "rarer_excess_pp": excess.loc[date, right] * 100,
                "rarer_history_pct": percentiles.loc[date, right] * 100,
            })
            if len(chosen_dates) == 3:
                break
    write_table(pd.DataFrame(cases), output, "temporal_strength_cases.csv")


def scaled(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0)
    scale = np.linalg.norm(centered, axis=0)
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 1e-12)


def remove_market(returns: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    prior_var = market.rolling(HISTORY).var().shift(1)
    prior_market_mean = market.rolling(HISTORY).mean().shift(1)
    prior_sector_mean = returns.rolling(HISTORY).mean().shift(1)
    beta = returns.rolling(HISTORY).cov(market).shift(1).div(prior_var, axis=0)
    return returns.sub(prior_sector_mean).sub(beta.mul(market - prior_market_mean, axis=0))


def lag_matrices(
    residuals: pd.DataFrame, horizons: dict[str, pd.DataFrame], eligible: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    controls = residuals.shift(1).rolling(5).mean()
    mask = eligible & residuals.notna().all(axis=1) & controls.notna().all(axis=1)
    for future in horizons.values():
        mask &= future.notna().all(axis=1)
    x = residuals.loc[mask].to_numpy()
    y = np.stack([frame.loc[mask].to_numpy() for frame in horizons.values()], axis=-1)
    prior = controls.loc[mask].to_numpy()
    n, count = x.shape
    if n == 0:
        raise ValueError("Empty complete price window in lead/lag scan.")
    x_adjusted = np.empty((n, count, count))
    y_adjusted = np.empty_like(y)
    for j in range(count):
        control = np.column_stack([np.ones(n), x[:, j], prior[:, j]])
        q, _ = np.linalg.qr(control, mode="reduced")
        x_adjusted[:, j, :] = scaled(x - q @ (q.T @ x))
        y_adjusted[:, j, :] = scaled(y[:, j, :] - q @ (q.T @ y[:, j, :]))
    uncontrolled = np.einsum(
        "ti,tjh->jih",
        scaled(x),
        scaled(y),
        optimize=True,
    )
    adjusted = np.einsum("tji,tjh->jih", x_adjusted, y_adjusted, optimize=True)
    return uncontrolled, adjusted, x_adjusted, y_adjusted


def make_interpretation_examples(
    origin: str,
    target: str,
    residuals: pd.DataFrame,
    names: dict[str, str],
    output: Path,
) -> None:
    origin_past_q80 = residuals[origin].rolling(HISTORY).quantile(0.8).shift(1)
    target_past_q80 = residuals[target].rolling(HISTORY).quantile(0.8).shift(1)
    target_next_strong = residuals[target].shift(-1).gt(target_past_q80)
    valid = (
        origin_past_q80.notna() & target_past_q80.notna()
        & residuals[[origin, target]].notna().all(axis=1) & residuals[target].shift(-1).notna()
    )
    origin_strong = residuals[origin].gt(origin_past_q80)
    target_strong = residuals[target].gt(target_past_q80)
    next_date = pd.Series(residuals.index, index=residuals.index).shift(-1)
    cases = []
    for label, selected in {
        "both_strong_no_follow_through": valid & origin_strong & target_strong & ~target_next_strong,
        "target_initially_quiet_next_day_strong": valid & origin_strong & ~target_strong & target_next_strong,
    }.items():
        for date in residuals.loc[selected].index[-2:]:
            cases.append({
                "case": label,
                "date": date.strftime("%Y-%m-%d"),
                "next_date": next_date.loc[date].strftime("%Y-%m-%d"),
                "origin": origin,
                "origin_name": names.get(origin, origin),
                "target": target,
                "target_name": names.get(target, target),
                "origin_residual_pp": residuals.loc[date, origin] * 100,
                "origin_prior_q80_pp": origin_past_q80.loc[date] * 100,
                "target_residual_pp": residuals.loc[date, target] * 100,
                "target_next_residual_pp": residuals.loc[next_date.loc[date], target] * 100,
                "target_prior_q80_pp": target_past_q80.loc[date] * 100,
            })
    write_table(pd.DataFrame(cases), output, "temporal_lag_cases.csv")



def event_rates_and_sensitivity(
    results: pd.DataFrame,
    base_residuals: pd.DataFrame,
    alternatives: dict[str, pd.DataFrame],
    split: pd.Timestamp,
    output: Path,
) -> None:
    next_up = results.loc[results["horizon"].eq("daily_1")].nlargest(2, "partial_corr")
    next_down = results.loc[results["horizon"].eq("daily_1")].nsmallest(1, "partial_corr")
    longest = results.head(3)
    events = []
    sensitivity = []
    used = pd.concat([next_up, next_down, longest], ignore_index=True)
    for pair in used.itertuples(index=False):
        days, cumulative = LAG_HORIZONS[pair.horizon]
        for benchmark, residuals in alternatives.items():
            x = residuals[pair.origin]
            y = residuals[pair.target]
            outcome = y.rolling(days).sum().shift(-days) if cumulative else y.shift(-days)
            frame = pd.concat(
                [x, outcome, y, y.shift(1).rolling(5).mean()], axis=1, keys=["x", "y", "c1", "c2"]
            ).iloc[: len(residuals) - max(days for days, _ in LAG_HORIZONS.values())].dropna()
            rank = frame.rank()
            cap = frame[["x", "y"]].abs().quantile(0.99)
            clipped = frame.copy()
            for col in ["x", "y"]:
                clipped[col] = clipped[col].clip(-cap[col], cap[col])
            for variant, data in [("level", frame), ("rank_all_variables", rank), ("clip_top_1pct_abs", clipped)]:
                axis = data[["x", "y"]].to_numpy()
                basis = np.column_stack([np.ones(len(data)), data[["c1", "c2"]]])
                q, _ = np.linalg.qr(basis, mode="reduced")
                adj = scaled(axis - q @ (q.T @ axis))
                sensitivity.append({
                    "origin": pair.origin,
                    "origin_name": pair.origin_name,
                    "target": pair.target,
                    "target_name": pair.target_name,
                    "horizon": pair.horizon,
                    "benchmark": benchmark,
                    "variant": variant,
                    "n": len(data),
                    "partial_corr": adj[:, 0] @ adj[:, 1],
                })
        if pair.horizon != "daily_1":
            continue
        x = base_residuals[pair.origin]
        y = base_residuals[pair.target]
        prior_x = x.rolling(HISTORY).quantile(0.8).shift(1)
        prior_y = y.rolling(HISTORY).quantile(0.8).shift(1)
        a_strong, b_strong = x.gt(prior_x), y.gt(prior_y)
        b_next = y.shift(-1).gt(prior_y)
        valid = x.notna() & y.notna() & prior_x.notna() & prior_y.notna()
        for period, in_period in periods(x.index, split).items():
            local = pd.Series(in_period, index=x.index)
            can_forecast = local & local.shift(-1, fill_value=False) & y.shift(-1).notna()
            for timing, when, target_hit in [
                ("same_day", local, b_strong),
                ("next_day", can_forecast, b_next),
                ("next_day_target_initially_not_strong", can_forecast & ~b_strong, b_next),
            ]:
                take = valid & when
                trigger = target_hit.loc[take & a_strong]
                control = target_hit.loc[take & ~a_strong]
                events.append({
                    "origin": pair.origin,
                    "origin_name": pair.origin_name,
                    "target": pair.target,
                    "target_name": pair.target_name,
                    "period": period,
                    "timing": timing,
                    "trigger_n": len(trigger),
                    "trigger_hit_n": int(trigger.sum()),
                    "trigger_pct": trigger.mean() * 100,
                    "control_n": len(control),
                    "control_hit_n": int(control.sum()),
                    "control_pct": control.mean() * 100,
                    "difference_pp": (trigger.mean() - control.mean()) * 100,
                })
    write_table(pd.DataFrame(events), output, "temporal_lag_event_rates.csv")
    write_table(pd.DataFrame(sensitivity), output, "temporal_lag_robustness.csv")


def lead_lag_scan(
    returns: pd.DataFrame,
    market: pd.Series,
    names: dict[str, str],
    split: pd.Timestamp,
    null_runs: int,
    output: Path,
    benchmark: str,
    alternatives: dict[str, pd.Series],
) -> None:
    residuals = remove_market(returns, market)
    futures = {
        name: residuals.rolling(days).sum().shift(-days) if cumulative else residuals.shift(-days)
        for name, (days, cumulative) in LAG_HORIZONS.items()
    }
    max_horizon = max(days for days, _ in LAG_HORIZONS.values())
    regions = periods(residuals.index, split)
    lag_outputs = {}
    for name, valid in regions.items():
        region = pd.Series(valid, index=residuals.index)
        inside = region & region.shift(-max_horizon, fill_value=False)
        lag_outputs[name] = lag_matrices(residuals, futures, inside.to_numpy())

    raw, partial, x_adjusted, y_adjusted = lag_outputs["full"]
    early_partial = lag_outputs["early"][1]
    late_partial = lag_outputs["late"][1]
    same_day = residuals.corr().reindex(index=returns.columns, columns=returns.columns)
    n_full, n_early, n_late = (len(lag_outputs[period][2]) for period in regions)
    codes = list(returns.columns)
    rows = []
    for horizon_index, horizon_name in enumerate(LAG_HORIZONS):
        for target_index, target in enumerate(codes):
            for origin_index, origin in enumerate(codes):
                if target == origin:
                    continue
                rows.append({
                    "origin": origin,
                    "origin_name": names.get(origin, origin),
                    "target": target,
                    "target_name": names.get(target, target),
                    "horizon": horizon_name,
                    "n": n_full,
                    "n_early": n_early,
                    "n_late": n_late,
                    "same_day_residual_corr": same_day.loc[target, origin],
                    "raw_corr": raw[target_index, origin_index, horizon_index],
                    "partial_corr": partial[target_index, origin_index, horizon_index],
                    "early_partial_corr": early_partial[target_index, origin_index, horizon_index],
                    "late_partial_corr": late_partial[target_index, origin_index, horizon_index],
                    "reverse_partial_corr": partial[origin_index, target_index, horizon_index],
                })
    results = pd.DataFrame(rows)
    results["abs_partial_corr"] = results["partial_corr"].abs()
    results = results.sort_values("abs_partial_corr", ascending=False)
    write_table(results, output, "temporal_lags.csv")

    # Common circular offset retains the cross-sectional dependence and order of
    # the residualized signal array. Leave nearby displacements out of the comparison.
    shift_min = 25
    shifts = np.arange(shift_min, n_full - shift_min + 1)
    take = min(null_runs, len(shifts))
    if take == 0:
        raise ValueError("Too few observations for the requested timing baseline.")
    chosen_shifts = np.random.default_rng(SEED).choice(shifts, take, replace=False)
    off_diagonal = ~np.eye(len(codes), dtype=bool)
    null_max = []
    null_horizon = []
    for lag in chosen_shifts:
        shifted = np.roll(x_adjusted, int(lag), axis=0)
        placebo = np.einsum("tji,tjh->jih", shifted, y_adjusted, optimize=True)
        max_by_horizon = np.abs(placebo[off_diagonal]).max(axis=0)
        null_horizon.append(max_by_horizon)
        null_max.append(max_by_horizon.max())
    null_max = np.array(null_max)
    observed = results["abs_partial_corr"].iloc[0]
    write_table(pd.DataFrame([{
        "n_permutations": len(null_max),
        "n_tests": len(results),
        "n_full": n_full,
        "n_early": n_early,
        "n_late": n_late,
        "split_date": split.strftime("%Y-%m-%d"),
        "observed_max_abs": observed,
        "null_median": np.quantile(null_max, 0.50),
        "null_p95": np.quantile(null_max, 0.95),
        "p_all": (1 + np.count_nonzero(null_max >= observed)) / (1 + len(null_max)),
    }]), output, "temporal_lag_null.csv")
    null_by_horizon = np.array(null_horizon)
    horizon_rows = []
    for h, label in enumerate(LAG_HORIZONS):
        observed_h = results.loc[results["horizon"].eq(label), "abs_partial_corr"].max()
        null_column = null_by_horizon[:, h]
        horizon_rows.append({
            "horizon": label,
            "n_tests": len(codes) * (len(codes) - 1),
            "observed_max_abs": observed_h,
            "null_median": np.quantile(null_column, 0.50),
            "null_p95": np.quantile(null_column, 0.95),
            "p_horizon": (1 + np.count_nonzero(null_column >= observed_h)) / (1 + len(null_column)),
        })
    write_table(pd.DataFrame(horizon_rows), output, "temporal_lag_horizon_null.csv")
    sensitivity_residuals = {benchmark: residuals}
    for code, broad in alternatives.items():
        sensitivity_residuals[code] = remove_market(returns, broad.reindex(returns.index))
    event_rates_and_sensitivity(results, residuals, sensitivity_residuals, split, output)
    strongest_next = results.loc[results["horizon"].eq("daily_1") & results["partial_corr"].gt(0)].iloc[0]
    make_interpretation_examples(
        strongest_next["origin"], strongest_next["target"], residuals, names, output
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmark", default="000985")
    parser.add_argument("--split", default="2024-07-01")
    parser.add_argument("--null-runs", type=int, default=199)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    market, returns, names = load_panel(args.panel, args.benchmark)
    split = pd.Timestamp(args.split)
    industry_metrics(returns, market, names, args.out)
    excess_by_horizon = {
        days: compound(returns, days).sub(compound(market, days), axis=0)
        for days in RANK_HORIZONS
    }
    rank_persistence(excess_by_horizon, split, args.out)
    strength_cases(excess_by_horizon, names, args.out)
    alternative_codes = set(pd.read_csv(args.panel, dtype={"code": str}, usecols=["code"])["code"])
    alternatives = {
        code: load_panel(args.panel, code)[0] for code in ["000300", "000852"]
        if code != args.benchmark and code in alternative_codes
    }
    lead_lag_scan(returns, market, names, split, args.null_runs, args.out, args.benchmark, alternatives)
    print(f"{len(returns):,} benchmark sessions, {len(returns.columns)} industries")


if __name__ == "__main__":
    main()

