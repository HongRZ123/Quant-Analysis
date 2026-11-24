from __future__ import annotations

from pathlib import Path
import json
import os
import platform

import numpy as np
import pandas as pd
import pyarrow


SOURCE = Path(os.environ.get("QUANT_INDEX_MINUTE_DIR") or Path(__file__).resolve().parents[3] / "data" / "index_1m")
START, END = "2023-07-03", "2026-11-23"
DAILY_END = "2026-08-20"
BENCHMARK = "000300"
INDUSTRIES = (
    "801010", "801030", "801040", "801050", "801080", "801110", "801120", "801130", "801140", "801150",
    "801160", "801170", "801180", "801200", "801210", "801230", "801710", "801720", "801730", "801740",
    "801750", "801760", "801770", "801780", "801790", "801880", "801890", "801950", "801960", "801970",
    "801980",
)
CASE_DATES = ("2024-09-30", "2024-10-08", "2025-04-07", "2026-07-20", "2026-08-20")
CLOCK = ("10:00", "10:30", "11:00", "11:30", "13:30", "14:00", "14:30", "15:00")
GROUPS = {
    "tech": ("801080", "801750", "801760", "801770"),
    "construction": ("801180", "801710", "801720"),
    "energy": ("801950", "801960"),
    "all_industries": INDUSTRIES,
    "benchmark": (BENCHMARK,),
}


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=14))


def load_index(code):
    venue = "XSHG" if code == BENCHMARK else "INDX"
    path = SOURCE / f"{code}_{venue}_1m.parquet"
    span = [("datetime", ">=", pd.Timestamp(START)), ("datetime", "<", pd.Timestamp(END) + pd.Timedelta(days=1))]
    frame = pd.read_parquet(path, columns=["datetime", "open", "close", "volume", "total_turnover"], filters=span)
    ts = pd.to_datetime(frame["datetime"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    clock = ts.dt.hour * 60 + ts.dt.minute
    am, pm = clock.between(571, 690), clock.between(781, 900)
    regular = (am | pm) & ts.dt.second.eq(0) & ts.dt.microsecond.eq(0) & ts.dt.nanosecond.eq(0)
    date = ts.dt.normalize()
    outside = int((~regular).sum())
    d = frame.loc[regular].copy()
    d["date"] = date[regular]
    d["minute"] = clock[regular]
    d["slot"] = np.where(am[regular], (clock[regular] - 571) // 30, 4 + (clock[regular] - 781) // 30)
    d = d.sort_values(["date", "minute"], kind="stable")
    d["bad_price"] = ~(np.isfinite(d["open"]) & np.isfinite(d["close"]) & d["open"].gt(0) & d["close"].gt(0))
    d["bad_activity"] = ~(
        np.isfinite(d["total_turnover"]) & np.isfinite(d["volume"])
        & d["total_turnover"].ge(0) & d["volume"].ge(0)
    )
    daily = d.groupby("date", sort=True).agg(
        n=("minute", "size"), n_unique=("minute", "nunique"), open=("open", "first"), close=("close", "last"),
        bad_price=("bad_price", "sum"), bad_activity=("bad_activity", "sum"),
        amount=("total_turnover", "sum"), volume=("volume", "sum"),
        last_amount=("total_turnover", "last"), last_volume=("volume", "last"), last_minute=("minute", "last"),
    )
    daily["full_price"] = daily["n"].eq(240) & daily["n_unique"].eq(240) & daily["bad_price"].eq(0)
    daily["full_amount"] = daily["full_price"] & daily["bad_activity"].eq(0) & daily["amount"].gt(0) & daily["volume"].gt(0)
    blocks = d.groupby(["date", "slot"], sort=True).agg(
        close=("close", "last"), block_open=("open", "first"), amount=("total_turnover", "sum")
    )
    same_session = (blocks.index.get_level_values("slot") % 4) != 0
    previous = blocks["close"].groupby(level="date").shift()
    anchor = previous.where(same_session, blocks["block_open"])
    blocks["return"] = blocks["close"] / anchor - 1
    daily["close_final"] = daily["close"].where(daily["last_minute"].eq(900))
    daily["code"] = code
    info = {
        "code": code, "first": daily.index.min().date().isoformat(), "last": daily.index.max().date().isoformat(),
        "observed_days": len(daily), "price_240_days": int(daily["full_price"].sum()),
        "price_and_amount_240_days": int(daily["full_amount"].sum()),
        "missing_regular_minute_count_on_observed_days": int((240 - daily["n_unique"]).sum()),
        "duplicate_rows": int((daily["n"] - daily["n_unique"]).sum()),
        "outside_regular_clock_rows": outside,
        "bad_price_minute_rows": int(daily["bad_price"].sum()),
        "bad_activity_minute_rows": int(daily["bad_activity"].sum()),
        "zero_volume_minute_rows": int(d["volume"].eq(0).sum()),
        "zero_amount_minute_rows": int(d["total_turnover"].eq(0).sum()),
        "source_mtime_utc": pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat(),
        "source_bytes": path.stat().st_size,
    }
    return daily, blocks, info


def history_adjustment(block_returns):
    result = []
    for slot in range(8):
        subset = block_returns.xs(slot, level="slot")
        market = subset[BENCHMARK]
        ret = subset[list(INDUSTRIES)]
        beta = (ret.rolling(60, min_periods=40).cov(market).shift()
                .div(market.rolling(60, min_periods=40).var().shift(), axis=0))
        baseline = ret.rolling(60, min_periods=40).mean().shift()
        market_baseline = market.rolling(60, min_periods=40).mean().shift()
        residue = ret - baseline - beta.mul(market - market_baseline, axis=0)
        residue["slot"] = slot
        result.append(residue.reset_index())
    return pd.concat(result).set_index(["date", "slot"]).sort_index()


def vector_corr(x, y):
    return np.corrcoef(x.to_numpy().T, y.to_numpy().T)[:x.shape[1], x.shape[1]:]


def scan_price(ready_raw, adjusted):
    usable = adjusted.notna().all(axis=1)
    selected = ready_raw.loc[usable, list(INDUSTRIES)]
    adjusted = adjusted.loc[usable]
    slots = adjusted.index.get_level_values("slot")
    next_return = adjusted.groupby(level="date").shift(-1)
    valid = (slots % 4 != 3) & next_return.notna().all(axis=1)
    adj_now = adjusted.loc[valid]
    raw_now = selected.loc[valid]
    adj_next = next_return.loc[valid]
    raw_next = selected.groupby(level="date").shift(-1).loc[valid]
    advance = vector_corr(adj_now, adj_next)
    advance_raw = vector_corr(raw_now, raw_next)
    both = adj_now.corr().to_numpy()
    both_raw = raw_now.corr().to_numpy()
    autocorr = np.diag(advance)
    denom = np.sqrt(np.maximum(1e-14, (1-both**2) * (1-autocorr[None, :]**2)))
    partial = (advance - both * autocorr[None, :]) / denom
    offdiag = ~np.eye(len(INDUSTRIES), dtype=bool)
    metrics = {
        "same_sample_intervals": int(valid.sum()), "unique_days": adj_now.index.get_level_values("date").nunique(),
        "all_intraday_slots_before_adjacent_filter": len(adjusted),
        "raw_same": float(np.median(both_raw[offdiag])), "raw_next": float(np.median(advance_raw[offdiag])),
        "adjusted_same": float(np.median(both[offdiag])), "adjusted_next": float(np.median(advance[offdiag])),
        "median_abs_next_given_target_current": float(np.median(np.abs(partial[offdiag]))),
        "p90_abs_next_given_target_current": float(np.quantile(np.abs(partial[offdiag]), .9)),
    }
    rows = [
        {"i": a, "j": b, "raw_same": both_raw[i, j], "raw_next": advance_raw[i, j],
         "adjusted_same": both[i, j], "adjusted_next": advance[i, j], "adjusted_next_given_target_current": partial[i, j]}
        for i, a in enumerate(INDUSTRIES) for j, b in enumerate(INDUSTRIES) if i != j
    ]
    return metrics, rows, adj_now.index.get_level_values("date").unique()


def case_table(blocks, daily, price_days, matched_days):
    time_close = blocks["close"]
    previous_close = daily["close_final"].shift()
    now_amount = blocks["amount"].loc[matched_days]
    outputs = []
    for group, codes in GROUPS.items():
        time_amount = now_amount[list(codes)].sum(axis=1)
        amount_per_slot = time_amount.unstack("slot")
        median_amount = amount_per_slot.shift(1).rolling(20, min_periods=15).median()
        for label in CASE_DATES:
            date = pd.Timestamp(label)
            if date not in price_days:
                continue
            base = daily["open"].loc[date, list(codes)]
            past = previous_close.loc[date, list(codes)]
            seq = time_close.loc[date, list(codes)]
            change_from_open = seq.div(base, axis=1).sub(1).mean(axis=1)
            change_from_prior_close = seq.div(past, axis=1).sub(1).mean(axis=1, skipna=False)
            opening_gap = (base / past - 1).mean(skipna=False)
            for slot in range(8):
                factor = (amount_per_slot.at[date, slot] / median_amount.at[date, slot]
                          if date in matched_days and median_amount.at[date, slot] > 0 else None)
                outputs.append({
                    "date": label, "group": group, "slot": slot, "time": CLOCK[slot],
                    "intraday_from_open_pct": float(change_from_open.loc[slot]*100),
                    "change_from_prior_close_pct": float(change_from_prior_close.loc[slot]*100) if np.isfinite(change_from_prior_close.loc[slot]) else None,
                    "opening_gap_pct": float(opening_gap*100) if np.isfinite(opening_gap) else None, "slot_amount_factor": factor,
                })
    return outputs


def main():
    bars, days, coverage = {}, {}, []
    for code in (BENCHMARK, *INDUSTRIES):
        days[code], bars[code], info = load_index(code)
        coverage.append(info)
    calendar = days[BENCHMARK].index
    daily = {field: pd.DataFrame({code: frame[field].reindex(calendar) for code, frame in days.items()})
             for field in ("open", "close_final", "full_price", "full_amount")}
    counts_price = daily["full_price"].fillna(False).sum(axis=1)
    counts_joint = daily["full_amount"].fillna(False).sum(axis=1)
    audit_days = pd.DataFrame({"price_codes": counts_price, "amount_codes": counts_joint}).reset_index()
    for row, code in zip(coverage, (BENCHMARK, *INDUSTRIES)):
        row["no_rows_benchmark_days"] = len(calendar.difference(days[code].index))
    price_days = counts_price.index[counts_price.eq(len(days))]
    matched_days = counts_joint.index[counts_joint.eq(len(days))]
    comparison_days = price_days[price_days <= DAILY_END]
    cubes = {field: pd.DataFrame({k: f[field] for k, f in bars.items()}).sort_index()
             for field in ("close", "return", "amount")}
    ready = cubes["return"].loc[comparison_days]
    adjusted = history_adjustment(ready)
    metrics, pairs, analysis_days = scan_price(ready, adjusted)
    recon = pd.concat([
        frame.loc[frame.index.isin(pd.to_datetime(CASE_DATES)),
                  ["code", "close", "amount", "last_amount", "volume", "last_volume", "full_amount"]].reset_index()
        for frame in days.values()
    ], ignore_index=True)
    summary = {
        "source": "Industry index minute archive", "window_start": START, "window_end": END, "benchmark": BENCHMARK,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "pyarrow": pyarrow.__version__},
        "calendar_days": len(calendar), "full_price_days": len(price_days), "full_joint_days": len(matched_days),
        "all_codes": len(days),
        "price_boundaries": [price_days.min().date().isoformat(), price_days.max().date().isoformat()],
        "comparison_boundaries": [analysis_days.min().date().isoformat(), analysis_days.max().date().isoformat()],
        "price_overlap_days_before_warmup": len(comparison_days),
        "full_joint_overlap_days": int((matched_days <= DAILY_END).sum()),
        "available_cases": [d for d in CASE_DATES if pd.Timestamp(d) in price_days],
        "metrics": metrics,
    }
    print(json.dumps({
        "summary": summary, "coverage": coverage, "coverage_dates": records(audit_days),
        "pairs": pairs, "comparison_days": [d.date().isoformat() for d in analysis_days],
        "cases": case_table(cubes, daily, price_days, matched_days),
        "reconciliation": records(recon),
    }, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()


