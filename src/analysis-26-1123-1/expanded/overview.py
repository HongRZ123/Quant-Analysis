from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from history_scan import ERAS, REFERENCE, ROOT, read_index
from layer_scan import metadata


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def source_tables(path, old_path):
    symbols=metadata(path.with_name("instruments.pk"))
    rows=[]
    fields=("close","prev_close","volume","total_turnover")
    snapshots={"primary": {"source":"RQAlpha Plus index bundle","sha256":hash_file(path),"bytes":path.stat().st_size}}
    with h5py.File(path,"r") as f:
        for key in sorted(f.keys()):
            if not (key.startswith(("801","85")) or key in REFERENCE):
                continue
            rec=symbols.get(key,{})
            a=f[key]
            def date(n):
                return str(n)[:8]
            rows.append({"code":key,"symbol":rec.get("symbol"),"listed_date":rec.get("listed_date"),
                         "delisted_date":rec.get("de_listed_date"),"first_raw":date(a[0]["datetime"]),
                         "last_raw":date(a[-1]["datetime"]),"record_count":len(a),
                         "fields":" ".join(a.dtype.names)})
    identity=pd.DataFrame(rows)
    parity=[]
    if old_path.is_file():
        snapshots["secondary"]={"source":"Legacy RQAlpha index bundle","sha256":hash_file(old_path),"bytes":old_path.stat().st_size}
        with h5py.File(path,"r") as primary,h5py.File(old_path,"r") as old:
            for label,(d0,d1,idx) in ERAS.items():
                for key in [c+".INDX" for c in idx]+["801003.INDX","000985.XSHG","000300.XSHG"]:
                    if key not in old or key not in primary:
                        continue
                    a=read_index(primary,key).loc[d0:d1]
                    b=read_index(old,key).loc[d0:d1]
                    matched=a.index.intersection(b.index)
                    # Equality is checked on the overlapping dates, independently for each field.
                    d={"era":label,"key":key,"n_overlap":len(matched)}
                    d["first"]=str(matched[0].date()) if len(matched) else None
                    d["last"]=str(matched[-1].date()) if len(matched) else None
                    for k in fields:
                        d["different_"+k]=int((a.loc[matched,k]!=b.loc[matched,k]).sum())
                    parity.append(d)
    return identity,pd.DataFrame(parity),snapshots


def retained_level2(out):
    coverage=pd.read_csv(out/"l2_coverage.csv",dtype={"index_code":str,"parent_code":str})
    new=coverage.loc[coverage.era.eq("SW2021")&coverage.accepted&coverage.revision.eq("2021保留")].set_index("index_code")
    old=coverage.loc[coverage.era.eq("SW2014")&coverage.accepted].set_index("index_code")
    joined=old[["parent_code"]].join(new[["parent_code"]],rsuffix="_new",how="inner")
    keep=joined.index[joined.parent_code.eq(joined.parent_code_new)]
    edges=pd.read_csv(out/"l2_relationships.csv",dtype={"i":str,"j":str,"parent_i":str,"parent_j":str})
    edges["pair"]=edges.apply(lambda r: "|".join(sorted((r.i,r.j))),axis=1)
    edges=edges.loc[edges.i.isin(keep)&edges.j.isin(keep)&edges.parent_i.eq(edges.parent_j)]
    matched=edges.pivot(index="pair",columns="era",values=["raw","adjusted","both_high","independence"])
    matched.columns=["_".join(map(str,c)) for c in matched.columns]
    matched=matched.dropna()
    return matched.reset_index(),len(keep)


def l1_counts(out):
    read=lambda name:pd.read_csv(out/f"{name}.csv",dtype={"i":str,"j":str,"code":str})
    result=[]
    lag=read("long_lag")
    tails=read("long_pair")
    at=read("long_activity")
    directional=read("long_directional_tail")
    groups=read("long_stable_group_pair")
    for e in ERAS:
        chosen=lag.loc[lag.era.eq(e)]
        full=chosen.loc[chosen.segment.eq("all")]
        sliced=chosen.loc[chosen.segment.ne("all")]
        t=tails.loc[tails.era.eq(e)]
        v=at.loc[at.era.eq(e)&~at.i.eq(at.j)]
        direct=directional.loc[directional.era.eq(e)]
        g=groups.loc[groups.era.eq(e)]
        row={"era":e,"tail_n":int(t.tail_n.iloc[0]),
             "median_upper_lift_pp":float(100*(t.upper_rate-t.upper_base).median()),
             "median_lower_lift_pp":float(100*(t.lower_rate-t.lower_base).median()),
             "median_opposite_lift_pp":float(100*(t.opposite_rate-t.opposite_base).median()),
             "median_directed_next_upper_lift_pp":float(100*(direct.next_upper_event-direct.next_upper_base).median()),
             "median_directed_trigger_n":int(direct.event_n.median()),
             "median_directed_control_n":int(direct.base_n.median()),
             "stable_business_raw":float(g.raw.median()),"stable_business_eq_sw_A":float(g.adjusted.median())}
        for horizon in full.horizon.unique():
            view=full.loc[full.horizon.eq(horizon)]
            split=sliced.loc[sliced.horizon.eq(horizon)].pivot(index=["i","j"],columns="segment",values="partial")
            row[horizon+"_absolute_median"]=float(view.partial.abs().median())
            row[horizon+"_n"]=int(view.n.iloc[0])
            row[horizon+"_same_sign_in_all_segments_gt_point05_share"]=float(
                (split.gt(.05).all(axis=1)|split.lt(-.05).all(axis=1)).mean())
        for (measure,step),values in v.groupby(["measure","horizon"]):
            prefix=f"{measure}_{step}"
            row[prefix+"_correlation_median"]=values.activity_activity.median()
            row[prefix+"_to_price_abs_median"]=values.activity_price.abs().median()
        result.append(row)
    return pd.DataFrame(result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",type=Path,default=Path.home()/".rqalpha-plus"/"bundle"/"indexes.h5")
    p.add_argument("--old",type=Path,default=(Path.home() / ".rqalpha" / "bundle" / "indexes.h5"))
    args=p.parse_args()
    out=ROOT/"evidence"
    ids,same,source=source_tables(args.bundle,args.old)
    kept,n=retained_level2(out)
    stats=l1_counts(out)
    for stem,frame in {"pc_index_identity":ids,"archive_version_parity":same,
                      "l2_retained_same_parent_edges":kept,"l1_cross_period_summary":stats}.items():
        frame.to_csv(out/f"{stem}.csv",index=False,encoding="utf-8-sig",float_format="%.9g")
    metadata_out={"source":source,"retained_l2_count":n,"retained_same_parent_l2_pairs":len(kept),
                  "matched_l2_pair_medians":kept.drop(columns="pair").median().to_dict(),
                  "identifier_catalogue_entries":len(ids)}
    (out/"source_and_matching_audit.json").write_text(json.dumps(metadata_out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(metadata_out,ensure_ascii=False,indent=2))
    if not same.empty:
        print(same.groupby("era")[["n_overlap","different_close","different_prev_close","different_volume","different_total_turnover"]].agg(
            {"n_overlap":"min",**{k:"sum" for k in same if k.startswith("different_")}}).to_string())


if __name__=="__main__":
    main()

