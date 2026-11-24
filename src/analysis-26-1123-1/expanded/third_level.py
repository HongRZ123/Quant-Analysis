from __future__ import annotations

import argparse
import json
from pathlib import Path
import h5py
import pandas as pd

from history_scan import ERAS, MAIN_BROAD, ROOT, residual, read_index
from layer_scan import band_align, child_edges, metadata, CATALOGUE_2021


def code(v):
    return str(v).zfill(6)


def taxonomy(source,dest):
    if not source.is_file():
        return pd.read_csv(dest,dtype={"index_code":str,"parent_code":str})
    full=pd.read_html(source,encoding="utf-8")[0]
    l2=full[full["指数类别"].eq("二级行业")].set_index(["一级行业","二级行业"])["指数代码"].map(code)
    table=full.loc[full["指数类别"].eq("三级行业")].copy()
    records=[]
    for row in table.to_dict(orient="records"):
        coords=row["一级行业"],row["二级行业"]
        records.append({"index_code":code(row["指数代码"]),"parent_code":l2.loc[coords],"name":row["三级行业"],
                        "parent_name":row["二级行业"],"level1":row["一级行业"],"public":int(row["是否发布"]),
                        "catalogue":CATALOGUE_2021})
    out=pd.DataFrame(records)
    out.to_csv(dest,index=False,encoding="utf-8-sig")
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",type=Path,default=Path.home()/".rqalpha-plus"/"bundle"/"indexes.h5")
    a=p.parse_args()
    out=ROOT/"evidence"
    roster=taxonomy(ROOT/"inputs"/"sw2021_tushare_catalog.html",out/"taxonomy_sw2021_l3.csv")
    md=metadata(a.bundle.parent/"instruments.pk")
    flags, values = [], {}
    start,end,_=ERAS["SW2021"]
    with h5py.File(a.bundle,"r") as h:
        dates=read_index(h,MAIN_BROAD).loc[start:end].index
        m=band_align(h,MAIN_BROAD,dates)[1].iloc[1:]
        for row in roster.to_dict(orient="records"):
            key=row["index_code"]+".INDX"
            name=key in h
            info=md.get(key,{})
            row.update({"observed":name,"listed":info.get("listed_date"),"delisted":info.get("de_listed_date")})
            if name:
                x,r=band_align(h,key,dates)
                row.update({"price_n":int(r.notna().sum()),"amount_n":int(x.total_turnover.gt(0).sum()),
                            "volume_n":int(x.volume.gt(0).sum()),
                            "first_valid":str(r.first_valid_index()),"last_valid":str(r.last_valid_index())})
                fresh=bool(info.get("listed_date") and info["listed_date"]>start)
                if row["public"] and not fresh and row["price_n"]==len(dates)-1:
                    values[row["index_code"]]=r.iloc[1:]
            row["used"]=row["index_code"] in values
            flags.append(row)
    df=pd.DataFrame(flags)
    ret=pd.DataFrame(values)
    rs=residual(ret,m)
    edges=child_edges(ret,rs,df)
    same=edges.loc[edges.parent_i.eq(edges.parent_j)]
    cross=edges.loc[~edges.parent_i.eq(edges.parent_j)]
    def s(a):
        return {"pairs":len(a),"raw":a.raw.median(),"adjusted":a.adjusted.median(),
                "both_upper_excess_pp":100*(a.both_high-a.independence).median()}
    summary={"candidates":len(df),"with_HDF":int(df.observed.sum()),"with_published_HDF":int((df.observed&df.public.eq(1)).sum()),
             "used":len(ret.columns),"parents":int(df.loc[df.used,"parent_code"].nunique()),"n":len(ret),
             "same":s(same),"cross":s(cross)}
    df.to_csv(out/"l3_coverage.csv",index=False,encoding="utf-8-sig")
    edges.to_csv(out/"l3_relationships.csv.gz",index=False,encoding="utf-8-sig",compression="gzip",float_format="%.9g")
    (out/"l3_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":
    main()

