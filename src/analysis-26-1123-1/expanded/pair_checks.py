from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_panel import INDUSTRIES


def market_adjusted(ret, market, lookback=120):
    history = market.shift(1).rolling(lookback, min_periods=90)
    beta = ret.shift(1).rolling(lookback, min_periods=90).cov(market.shift(1)).div(history.var(), axis=0)
    intercept = ret.shift(1).rolling(lookback, min_periods=90).mean() - beta.mul(history.mean(), axis=0)
    return ret - intercept - beta.mul(market, axis=0)


def state_masks(market, index):
    trailing = market.shift(1).rolling(20, min_periods=20)
    sigma = trailing.std()
    typical = sigma.shift(1).rolling(120, min_periods=90).median()
    signed = trailing.sum()
    return {
        "all": pd.Series(True, index=index),
        "early": pd.Series(index < "2024-07-01", index=index),
        "late": pd.Series(index >= "2024-07-01", index=index),
        "high_vol_t1": sigma.gt(typical),
        "low_vol_t1": sigma.le(typical),
        "uptrend_t1": signed.gt(0),
        "downtrend_t1": signed.le(0),
    }


def metric(x, y, mask):
    x, y = x[mask], y[mask]
    return (x.corr(y) if len(x) >= 25 else np.nan), len(x)


def pair_tails(residuals):
    history = residuals.shift(1).rolling(120, min_periods=90)
    low = history.quantile(.2)
    high = history.quantile(.8)
    known = low.notna() & residuals.notna()
    return (residuals.gt(high).where(known), residuals.lt(low).where(known))


def tail_metrics(high, low):
    hi_a, hi_b = high
    lo_a, lo_b = low
    known = hi_a.notna() & hi_b.notna() & lo_a.notna() & lo_b.notna()
    high_a, high_b, low_a, low_b = (s[known].astype(bool) for s in (hi_a, hi_b, lo_a, lo_b))
    if not known.any():
        return {}
    return {
        "tail_n": int(known.sum()),
        "both_high_n": int((high_a & high_b).sum()),
        "both_high_rate": float((high_a & high_b).mean()),
        "both_high_independent_rate": float(high_a.mean() * high_b.mean()),
        "both_low_n": int((low_a & low_b).sum()),
        "both_low_rate": float((low_a & low_b).mean()),
        "both_low_independent_rate": float(low_a.mean() * low_b.mean()),
        "opposite_n": int(((high_a & low_b) | (low_a & high_b)).sum()),
        "opposite_rate": float(((high_a & low_b) | (low_a & high_b)).mean()),
        "opposite_independent_rate": float(high_a.mean()*low_b.mean() + low_a.mean()*high_b.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    work = args.workdir
    panel = pd.read_csv(work / "panel.csv", dtype={"code": str}, parse_dates=["date"])
    returns = (panel.assign(ret=panel.close / panel.prev_close - 1)
               .pivot(index="date", columns="code", values="ret").sort_index())
    raw = returns[list(INDUSTRIES)]
    standards = {code: market_adjusted(raw, returns[code]) for code in ("000985", "000300", "000852")}
    high, low = pair_tails(standards["000985"])
    market_total = raw.sum(axis=1, min_count=len(raw.columns))
    masks = state_masks(returns["000985"], raw.index)
    rows, impact_rows = [], []
    for a, b in combinations(raw.columns, 2):
        peers = (market_total - raw[a] - raw[b]) / (len(raw.columns) - 2)
        excluded = market_adjusted(raw[[a, b]], peers)
        views = {"raw": raw[[a, b]], **{k: v[[a, b]] for k, v in standards.items()}, "peer_excluded": excluded}
        joint = pd.concat([frame[[a, b]] for frame in views.values()], axis=1).notna().all(axis=1)
        baseline = standards["000985"][[a, b]].loc[joint]
        standardized = (baseline - baseline.mean()) / baseline.std()
        cross = standardized[a] * standardized[b]
        top = cross.abs().nlargest(5)
        keep = joint & ~joint.index.isin(top.index)
        for period, scope in masks.items():
            lookup = joint & scope
            row = {"i": a, "j": b, "state": period, "n": int(lookup.sum())}
            for label, view in views.items():
                row[f"corr_{label}"] = metric(view[a], view[b], lookup)[0]
            tail_known = (high[a].where(scope), high[b].where(scope))
            row.update(tail_metrics(tail_known, (low[a].where(scope), low[b].where(scope))))
            if period == "all":
                row["corr_000985_ex_top5_pair_days"] = metric(
                    standards["000985"][a], standards["000985"][b], keep
                )[0]
            rows.append(row)
        for date in top.index:
            impact_rows.append({
                "i": a, "j": b, "date": date.date().isoformat(), "centered_std_cross_product": cross[date],
                "raw_i": raw.at[date, a], "raw_j": raw.at[date, b], "market": returns.at[date, "000985"],
                "adj_i": baseline.at[date, a], "adj_j": baseline.at[date, b],
            })
    out = work / "evidence"
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out / "pair_benchmark_tail.csv", index=False, encoding="utf-8-sig", float_format="%.8g")
    pd.DataFrame(impact_rows).to_csv(out / "pair_influential_dates.csv", index=False,
                                    encoding="utf-8-sig", float_format="%.8g")
    all_pairs = pairs.query('state == "all"').copy()
    all_pairs["outlier_change"] = (all_pairs.corr_000985 - all_pairs.corr_000985_ex_top5_pair_days).abs()
    all_pairs["peer_change"] = (all_pairs.corr_000985 - all_pairs.corr_peer_excluded).abs()
    all_pairs["hi_lift_pp"] = 100 * (all_pairs.both_high_rate - all_pairs.both_high_independent_rate)
    all_pairs["lo_lift_pp"] = 100 * (all_pairs.both_low_rate - all_pairs.both_low_independent_rate)
    all_pairs["opposite_lift_pp"] = 100 * (all_pairs.opposite_rate - all_pairs.opposite_independent_rate)
    by_state = pairs.groupby("state").agg(
        n=("n", "median"), raw=("corr_raw", "median"), adjusted=("corr_000985", "median"),
        peer_adjusted=("corr_peer_excluded", "median"), tail_n=("tail_n", "median")
    )
    by_state.to_csv(out / "pair_overview.csv", encoding="utf-8-sig", float_format="%.6g")
    state_matrix = pairs.pivot(index=["i", "j"], columns="state", values="corr_000985")
    all_index = all_pairs.set_index(["i", "j"])
    positive_flip = (state_matrix.early.gt(.10) & state_matrix.late.lt(-.10))
    negative_flip = (state_matrix.early.lt(-.10) & state_matrix.late.gt(.10))
    summary = {
        "pairs": len(all_pairs),
        "main_matched": by_state.to_dict(orient="index"),
        "full_pair_correlation_quantiles": all_pairs[[
            "corr_raw", "corr_000985", "corr_000300", "corr_000852",
            "corr_peer_excluded", "outlier_change", "peer_change", "hi_lift_pp",
            "lo_lift_pp", "opposite_lift_pp"]].quantile([.1, .5, .9]).to_dict(),
        "opposite_tail_lift_positive": int(all_pairs.opposite_lift_pp.gt(0).sum()),
        "peers_survive_both_above_point2": int((all_pairs.corr_000985.gt(.2) & all_pairs.corr_peer_excluded.gt(.2)).sum()),
        "correlation_sign_diff_peer": int(np.sign(all_pairs.corr_000985).ne(np.sign(all_pairs.corr_peer_excluded)).sum()),
        "jumps_over_0p10_across_halves": int((positive_flip | negative_flip).sum()),
        "stable_positive_both_halves": int((state_matrix.early.gt(.2) & state_matrix.late.gt(.2)).sum()),
        "stable_negative_both_halves": int((state_matrix.early.lt(-.2) & state_matrix.late.lt(-.2)).sum()),
        "large_shift_sample_examples": (state_matrix.assign(change=(state_matrix.early - state_matrix.late).abs())
                                         .nlargest(4, "change")[["early", "late"]].reset_index().to_dict(orient="records")),
        "extreme_day_sensitivity_examples": all_pairs.nlargest(4, "outlier_change")[["i", "j", "corr_000985",
            "corr_000985_ex_top5_pair_days", "outlier_change"]].to_dict(orient="records"),
        "robust_examples": state_matrix.assign(floor=state_matrix[["early", "late"]].min(axis=1),
                                             excl=all_index.corr_peer_excluded
                      ).nlargest(4,"floor")[["early","late","excl"]].reset_index().to_dict(orient="records"),
    }
    (out / "pair_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

