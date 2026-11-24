from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import group_transition as helper
from history_scan import ERAS, MAIN_BROAD, ROOT, REFERENCE, era_panel, read_index, residual
from structure import group_matrix


FROZEN = {
    "SW2003": ("2005-12-31","2010-01-01"),
    "SW2014": ("2014-12-31","2018-01-01"),
    "SW2021": ("2022-12-31","2024-07-01"),
}
SHARED_BENCHMARK = "801003.INDX"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",type=Path,default=Path.home()/".rqalpha-plus"/"bundle"/"indexes.h5")
    ns=p.parse_args()
    summary, tables = [], {}
    with h5py.File(ns.bundle,"r") as bundle:
        keys=set(REFERENCE)|{c+".INDX" for _,_,names in ERAS.values() for c in names}
        data={c:read_index(bundle,c) for c in keys if c in bundle}
    for era,(_,_,names) in ERAS.items():
        train,breakpoint=map(pd.Timestamp,FROZEN[era])
        _,fields=era_panel(data,era)
        subset=[*names,SHARED_BENCHMARK]
        r=fields["ret"][subset].dropna()
        a=fields["total_turnover"][list(names)].reindex(r.index)
        portfolio=residual(r[list(names)],r[SHARED_BENCHMARK]).dropna().loc[:train]
        groups=group_matrix(portfolio,.35)
        chosen={k:codes for k,codes in groups.items() if len(codes)>=2}
        names_per={k:"／".join(names[c] for c in codes) for k,codes in chosen.items()}
        helper.INDUSTRIES=names
        helper.BENCHMARK=SHARED_BENCHMARK
        helper.TRAIN_END=train
        helper.BREAK=breakpoint
        for n in (1,5):
            intervals, chosen_values = helper.fixed_group_blocks(r,a,chosen,n)
            events, eligible=helper.transitions(intervals,chosen_values,n)
            events["old_members"]=events["old"].map(names_per)
            events["new_members"]=events["new"].map(names_per)
            freqs=helper.frequency(events)
            null=helper.placebo(chosen_values["excess"].to_numpy(),intervals["segment"].to_numpy(),eligible,n)
            case=pd.DataFrame(helper.cases_for(events))
            current=freqs.loc[freqs.scope.eq("all")].iloc[0]
            bands=null[["rank_swap_pct","two_sided_pct","two_sided_pct_rank_swaps"]].quantile([.05,.5,.95])
            summary.append({"era":era,"horizon":n,"benchmark":SHARED_BENCHMARK,
                            "first_test":str(intervals.start.min().date()),"last_test":str(intervals.end.max().date()),
                            "train_n":len(portfolio),"train_last":str(portfolio.index[-1].date()),
                            "groups":len(chosen),"group_codes":sum(len(v) for v in chosen.values()),
                            "n":int(current.n),"rank_swap":current.rank_swap_pct,
                            "two_sided":current.two_sided_pct,"share_confirm":current.shares_confirm_pct,
                            "two_sided_pct_rank_swaps":current.two_sided_pct_rank_swaps,
                            "null_summary":bands.to_dict()})
            mapping=pd.DataFrame([{"group":g,"code":c,"name":names[c],"used":g in chosen,"width":n}
                                  for g,rs in groups.items() for c in rs])
            for key,item in {"group_long_events":events,"group_long_frequencies":freqs,
                             "group_long_reference":null,"group_long_cases":case,"group_long_formation":mapping}.items():
                item.insert(0,"era",era)
                tables.setdefault(key,[]).append(item)
    for name, portions in tables.items():
        pd.concat(portions,ignore_index=True).to_csv(ROOT/"evidence"/f"{name}.csv",index=False,
                    encoding="utf-8-sig",float_format="%.9g")
    (ROOT/"evidence"/"group_long_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    for row in summary:
        print(row["era"],row["horizon"],row["groups"],row["n"],row["rank_swap"],row["two_sided"],row["two_sided_pct_rank_swaps"],
              row["null_summary"]["two_sided_pct_rank_swaps"],flush=True)


if __name__=="__main__":
    main()

