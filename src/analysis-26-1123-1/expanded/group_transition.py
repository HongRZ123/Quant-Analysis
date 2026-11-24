from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pair_checks import market_adjusted
from prepare_panel import INDUSTRIES
from structure import baseline_calendar, correlation_values, group_matrix, grouped_edges


BENCHMARK = "000985"
BREAK = pd.Timestamp("2024-07-01")
TRAIN_END = pd.Timestamp("2022-12-31")
GROUP_CUT = 0.35
TARGET_PAIR = ("801750", "801770")
SOURCES = ("000985", "000300", "000852")
SEED = 20261124
DRAWS = 399


def load_panel(path):
    panel = pd.read_csv(path, dtype={"code": str}, parse_dates=["date"])
    returns = (panel.assign(ret=panel["close"] / panel["prev_close"] - 1)
               .pivot(index="date", columns="code", values="ret").sort_index())
    amount = panel.pivot(index="date", columns="code", values="amount").reindex(returns.index)
    columns = [*INDUSTRIES, *SOURCES]
    returns = returns[columns].dropna()
    amount = amount[list(INDUSTRIES)].reindex(returns.index)
    if amount.isna().any(axis=None) or amount.le(0).any(axis=None):
        raise ValueError("The fixed comparison needs valid amounts for all 31 industries on every eligible day.")
    return returns, amount


def fixed_group_blocks(returns, amount, groups, width):
    keep = returns.index[returns.index > TRAIN_END]
    states = baseline_calendar(returns[BENCHMARK])
    amount = amount.loc[keep]
    sector_codes = list(INDUSTRIES)
    history, group_history = [], []
    for segment, dates in (("early", keep[keep < BREAK]), ("late", keep[keep >= BREAK])):
        for index in range(0, len(dates) - width + 1, width):
            days = dates[index:index + width]
            compound = (1 + returns.loc[days]).prod() - 1
            turnover = amount.loc[days].sum()
            start, end = days.min(), days.max()
            info = states.loc[start]
            history.append({
                "id": end, "segment": segment, "start": start, "end": end, "market": compound[BENCHMARK],
                "down_breadth": float(compound[sector_codes].lt(0).mean()),
                "up_breadth": float(compound[sector_codes].gt(0).mean()),
                "prior_trend": info["trend_state"], "prior_vol": info["vol_state"],
            })
            for label, members in groups.items():
                value = compound[members].mean()
                group_history.append({
                    "id": end, "group": label, "raw": value, "excess": value - compound[BENCHMARK],
                    "share": turnover[members].sum() / turnover.sum(),
                })
    intervals = pd.DataFrame(history).set_index("id")
    block_values = pd.DataFrame(group_history)
    values = {name: block_values.pivot(index="id", columns="group", values=name)
              for name in ("raw", "excess", "share")}
    return intervals, values


def pairs_at_transition(excess, eligible):
    lead = excess.argmax(axis=1)
    selected = np.flatnonzero(eligible)
    prev, next_ = selected - 1, selected
    old, new = lead[prev], lead[next_]
    a0, a1 = excess[prev, old], excess[next_, old]
    b0, b1 = excess[prev, new], excess[next_, new]
    swap = old != new
    two_sided = swap & (a0 > 0) & (a1 < 0) & (b0 < 0) & (b1 > 0)
    return prev, next_, old, new, a0, a1, b0, b1, swap, two_sided


def transitions(intervals, values, width):
    eligible = intervals["segment"].eq(intervals["segment"].shift()).to_numpy()
    excess, group_raw, share = (values[key].to_numpy() for key in ("excess", "raw", "share"))
    prev, new_idx, old, new, a0, a1, b0, b1, swap, two_sided = pairs_at_transition(excess, eligible)
    m = intervals.iloc[new_idx].reset_index(drop=True)
    previous = intervals.iloc[prev].reset_index(drop=True)
    m["prior_start"], m["prior_end"] = previous.start, previous.end
    m["width"] = width
    codes = values["excess"].columns.to_numpy()
    m["old"], m["new"] = codes[old], codes[new]
    for label, before, current in (("old", prev, new_idx), ("new", prev, new_idx)):
        pick = old if label == "old" else new
        m[f"{label}_raw_before"] = group_raw[before, pick]
        m[f"{label}_raw_after"] = group_raw[current, pick]
        m[f"{label}_share_before"] = share[before, pick]
        m[f"{label}_share_after"] = share[current, pick]
        m[f"{label}_share_delta"] = share[current, pick] - share[before, pick]
    m["old_excess_before"], m["old_excess_after"] = a0, a1
    m["new_excess_before"], m["new_excess_after"] = b0, b1
    m["rank_swap"], m["two_sided"] = swap, two_sided
    m["shares_confirm"] = two_sided & m["old_share_delta"].lt(0) & m["new_share_delta"].gt(0)
    m["absolute_opposite"] = two_sided & m["old_raw_after"].lt(0) & m["new_raw_after"].gt(0)
    m["falling_swap"] = swap & m["market"].lt(0) & m["down_breadth"].ge(.75)
    m["falling_swap_both_down"] = m["falling_swap"] & m["old_raw_after"].lt(0) & m["new_raw_after"].lt(0)
    window, minimum = (120, 60) if width == 1 else (52, 24)
    shock_line = intervals["market"].abs().rolling(window, min_periods=minimum).quantile(.9).shift()
    m["shock_line"] = shock_line.iloc[new_idx].to_numpy()
    m["common_shock"] = (
        m["market"].abs().gt(m["shock_line"])
        & ((m["market"].lt(0) & m["down_breadth"].ge(.75))
           | (m["market"].gt(0) & m["up_breadth"].ge(.75)))
        & (np.sign(m["old_raw_after"]) == np.sign(m["market"]))
        & (np.sign(m["new_raw_after"]) == np.sign(m["market"]))
    )
    m["shared_shock_swap"] = swap & m["common_shock"]
    return m, eligible


def frequency(records):
    scopes = {
        "all": pd.Series(True, index=records.index), "early": records.segment.eq("early"),
        "late": records.segment.eq("late"), "prior_high_vol": records.prior_vol.eq("high"),
        "prior_normal_vol": records.prior_vol.eq("normal"), "prior_up": records.prior_trend.eq("up"),
        "prior_down": records.prior_trend.eq("down"),
        "broad_based_fall_ex_post": records.market.lt(0) & records.down_breadth.ge(.75),
        "common_shock_ex_post": records.common_shock,
    }
    columns = ("rank_swap", "two_sided", "shares_confirm", "absolute_opposite", "falling_swap_both_down", "shared_shock_swap")
    rows = []
    for label, mask in scopes.items():
        sample = records.loc[mask]
        n = len(sample)
        row = {"width": int(records["width"].iloc[0]), "scope": label, "n": n}
        for key in columns:
            row[key+"_n"] = int(sample[key].sum())
            row[key+"_pct"] = float(sample[key].mean() * 100) if n else None
        swaps, strict = row["rank_swap_n"], row["two_sided_n"]
        row["two_sided_pct_rank_swaps"] = strict / swaps * 100 if swaps else None
        row["shares_confirm_pct_two_sided"] = row["shares_confirm_n"] / strict * 100 if strict else None
        rows.append(row)
    return pd.DataFrame(rows)


def placebo(excess, segment, eligible, width):
    samples = []
    rng = np.random.default_rng(SEED + width)
    split = [np.flatnonzero(segment == label) for label in ("early", "late")]
    margin = 10 if width == 1 else 3
    for trial in range(DRAWS):
        shifted = np.empty_like(excess)
        for block in split:
            for column in range(excess.shape[1]):
                offset = rng.integers(margin, len(block)-margin+1)
                shifted[block,column] = np.roll(excess[block,column], int(offset))
        *_, swaps, two_sided = pairs_at_transition(shifted, eligible)
        samples.append({
            "width": width, "draw": trial, "rank_swap_pct": swaps.mean()*100,
            "two_sided_pct": two_sided.mean()*100,
            "two_sided_pct_rank_swaps": two_sided.sum()/swaps.sum()*100,
        })
    return pd.DataFrame(samples)


def cases_for(transitions):
    candidates = transitions.assign(
        score=transitions[["old_excess_before","old_excess_after","new_excess_before","new_excess_after"]].abs().min(axis=1),
        absolute_market=transitions.market.abs(),
    )
    specs = (
        ("handoff_with_shares_and_opposite_raw", candidates.shares_confirm & candidates.absolute_opposite, "score", True),
        ("rank_swap_with_both_down", candidates.falling_swap_both_down & ~candidates.two_sided, "absolute_market", True),
        ("rank_swap_joint_market_shock", candidates.shared_shock_swap & ~candidates.two_sided, "absolute_market", True),
        ("relative_handoff_without_share_confirmation", candidates.two_sided & ~candidates.shares_confirm, "score", True),
    )
    selected = []
    used = set()
    for label, mask, by, biggest in specs:
        filtered = candidates.loc[mask & ~candidates.end.isin(used)]
        if filtered.empty:
            continue
        row = filtered.sort_values(by, ascending=not biggest).iloc[0].to_dict()
        used.add(row["end"])
        row["case_type"] = label
        selected.append(row)
    return selected


def period_dates(common, mode, extreme):
    dates = common.difference(extreme) if mode != "full" else common
    a, b = dates[dates < BREAK], dates[dates >= BREAK]
    if mode == "trim_equal_n":
        length = min(len(a), len(b))
        return a[-length:], b[:length]
    return a, b


def structural_robustness(returns, frames):
    complete = pd.concat(frames, axis=1).dropna().index
    y2024 = complete[complete.year == 2024]
    extreme = returns.loc[y2024, BENCHMARK].abs().nlargest(5).index
    extremes = (returns.loc[extreme, [BENCHMARK]].rename(columns={BENCHMARK:"broad_return"})
                .rename_axis("date").reset_index())
    local_rows, pair_rows, members = [], [], []
    for mode in ("full", "trim_2024_top5", "trim_equal_n"):
        left, right = period_dates(y2024, mode, extreme)
        for label, frame in frames.items():
            first, second = frame.loc[left], frame.loc[right]
            c1, c2 = first.corr(), second.corr()
            g1, g2 = group_matrix(first, GROUP_CUT), group_matrix(second, GROUP_CUT)
            e1, e2 = grouped_edges(g1), grouped_edges(g2)
            local_rows.append({
                "sample": mode, "benchmark": label, "h1_n":len(left), "h2_n":len(right),
                "h1_start":left[0], "h1_end":left[-1], "h2_start":right[0], "h2_end":right[-1],
                "h1_group_count":len(g1), "h2_group_count":len(g2), "h1_within_group_edges":len(e1),
                "h2_within_group_edges":len(e2), "same_edges":len(e1&e2),
                "group_edge_jaccard":len(e1&e2)/len(e1|e2) if e1|e2 else None,
                "edge_pearson_across_halves":float(np.corrcoef(correlation_values(c1),correlation_values(c2))[0,1]),
                "computer_telecom_h1":c1.at[TARGET_PAIR[0],TARGET_PAIR[1]],
                "computer_telecom_h2":c2.at[TARGET_PAIR[0],TARGET_PAIR[1]],
            })
            for when, groups in (("2024H1",g1),("2024H2",g2)):
                members.extend({"sample":mode,"benchmark":label,"period":when,"group":g,"code":code,"name":INDUSTRIES[code]}
                               for g, codes in groups.items() for code in codes)

    pairs = returns[list(TARGET_PAIR)]
    remainder = [code for code in INDUSTRIES if code not in TARGET_PAIR]
    peer = returns[remainder].mean(axis=1)
    pair_frames = {"raw":pairs, **{key:market_adjusted(pairs,returns[key]) for key in SOURCES},
                   "pair_excluded":market_adjusted(pairs,peer)}
    common = pd.concat(pair_frames,axis=1).dropna().index
    for window, dates in (("long", common), ("2024", common[common.year == 2024])):
        for mode in ("full", "trim_2024_top5", "trim_equal_n"):
            first, second = period_dates(dates, mode, extreme)
            for label, view in pair_frames.items():
                a, b = TARGET_PAIR
                early = view.loc[first, a].corr(view.loc[first, b])
                late = view.loc[second, a].corr(view.loc[second, b])
                pair_rows.append({
                    "window": window, "sample": mode, "benchmark": label, "early_n": len(first), "late_n": len(second),
                    "early_start": first[0], "early_end": first[-1], "late_start": second[0], "late_end": second[-1],
                    "computer_telecom_early": early, "computer_telecom_late": late, "late_minus_early": late-early,
                })
    return pd.DataFrame(local_rows), pd.DataFrame(pair_rows), pd.DataFrame(members), extremes


def figure(full, null, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.5), sharex=True)
    fig.suptitle("榜单换位、相对强弱接替与成交份额", fontsize=14)
    display = ("rank_swap_pct", "two_sided_pct", "shares_confirm_pct")
    labels = ["领先组换位", "双方跨过宽基", "同时满足成交份额方向"]
    for axis, width in zip(axes, (1,5), strict=True):
        row = full[(full.width == width) & full.scope.eq("all")].iloc[0]
        perm = null[null.width == width]
        for pos, key in enumerate(display):
            value = row[key]
            axis.barh(pos, value, height=.45, color="#26637e")
            axis.text(value+1.3, pos, f"{value:.1f}%", va="center", fontsize=9)
            if key in perm:
                lo, hi = perm[key].quantile([.05,.95])
                axis.plot([lo,hi], [pos+.34,pos+.34], color="#b76530", linewidth=3)
        axis.set(title=("日度" if width==1 else "五交易日")+" · "+str(row.n)+" 次", yticks=range(3), yticklabels=labels,
                 xlim=(0,107), ylim=(2.6,-.6), xlabel="全部相邻同段区间中占比")
        axis.spines[["top","right","left"]].set_visible(False)
        axis.grid(axis="x", alpha=.2)
    fig.text(.12,.02,"蓝色为实测。橙线为各组在分段内独立循环错位的第 5–95 分位，成交条件只报告实测。",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.94))
    fig.savefig(out,dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    base = Path(__file__).resolve().parent
    parser.add_argument("--panel", type=Path, default=base / "panel.csv")
    ns = parser.parse_args()
    returns, amounts = load_panel(ns.panel)
    sectors = returns[list(INDUSTRIES)]
    views = {"raw":sectors, **{code:market_adjusted(sectors, returns[code]) for code in SOURCES}}
    formation = views[BENCHMARK].loc[:TRAIN_END].dropna()
    membership = group_matrix(formation, GROUP_CUT)
    teams = {key:codes for key,codes in membership.items() if len(codes)>1}
    file_map = {
        "handoff_group_members":pd.DataFrame([
            {"group":g, "code":code, "name":INDUSTRIES[code],"included":g in teams,"formation_n":len(formation)}
            for g,codes in membership.items() for code in codes]),
    }
    references, frequencies, dated_cases, transitions_all, rates = [],[],[],[],[]
    group_description = {g:"／".join(INDUSTRIES[c] for c in codes) for g,codes in teams.items()}
    for width in (1,5):
        intervals, values = fixed_group_blocks(returns, amounts, teams, width)
        transitions_frame, mask = transitions(intervals, values, width)
        transitions_frame["old_members"] = transitions_frame["old"].map(group_description)
        transitions_frame["new_members"] = transitions_frame["new"].map(group_description)
        transitions_all.append(transitions_frame)
        frequencies.append(frequency(transitions_frame))
        references.append(placebo(values["excess"].to_numpy(),intervals["segment"].to_numpy(),mask,width))
        dated_cases.extend(cases_for(transitions_frame))
        leader = values["excess"].idxmax(axis=1)
        for label in ("all","early","late"):
            use = intervals["segment"].eq(label) if label!="all" else pd.Series(True,index=intervals.index)
            for group in teams:
                rates.append({"width":width,"scope":label,"group":group,"n":int(use.sum()),
                              "positive_excess_pct":100*values["excess"].loc[use,group].gt(0).mean(),
                              "leader_pct":100*leader.loc[use].eq(group).mean()})
    frequency_table, null_table = pd.concat(frequencies),pd.concat(references)
    change,pair,members,extreme = structural_robustness(returns,views)
    file_map.update({
        "handoff_group_base_rates":pd.DataFrame(rates), "handoff_group_frequencies":frequency_table,
        "handoff_null_draws":null_table, "handoff_transitions":pd.concat(transitions_all),
        "handoff_examples":pd.DataFrame(dated_cases), "group_change_robustness":change,
        "group_change_members":members, "pair_break_robustness":pair,
        "robust_extreme_dates":extreme,
    })
    for stem, frame in file_map.items():
        frame.to_csv(base/"evidence"/f"{stem}.csv",encoding="utf-8-sig",index=False,float_format="%.9g")
    figure(frequency_table,null_table,base/"figures"/"group_handoff.png")
    summary = {
        "formation_start":formation.index[0].date().isoformat(),"formation_end":formation.index[-1].date().isoformat(),
        "formation_n":len(formation), "groups":group_description,
        "member_count":sum(len(codes) for codes in teams.values()),
        "full_scope":frequency_table.query("scope == 'all'").to_dict(orient="records"),
        "null_summary_by_width":{w:null_table.loc[null_table.width.eq(w),
            ["rank_swap_pct","two_sided_pct","two_sided_pct_rank_swaps"]].quantile([.05,.5,.95]).to_dict() for w in (1,5)},
        "sample_start":str(transitions_all[0].prior_start.min().date()),
        "sample_end":str(transitions_all[0].end.max().date()),
        "null_seeds":{"base":SEED,"draws_per_frequency":DRAWS},
    }
    (base/"evidence"/"group_followup_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

