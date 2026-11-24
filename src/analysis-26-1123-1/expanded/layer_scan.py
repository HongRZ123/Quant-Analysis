from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from history_scan import ERAS, MAIN_BROAD, ROOT, read_index, residual


# Published historical catalogue, with membership of each level-two index
# in the contemporaneous parent. This roster is an auditable subset of 104.
OLD_CATALOGUE = {
    "801010": "011 012 013 014 015 016 017 018", "801020": "021 022 023 024",
    "801030": "031 032 033 034 035 036 037", "801040": "041", "801050": "051 053 054 055",
    "801710": "061 711 712 713", "801720": "062 721 722 723 724 725",
    "801730": "071 731 732 733 734", "801890": "072 073 074 075 076",
    "801080": "081 082 083 084 085", "801880": "092 093 094",
    "801750": "101 222", "801770": "102 223", "801110": "111 112", "801120": "121 123",
    "801130": "131 132", "801140": "141 142 143 144", "801150": "151 152 153 154 155 156",
    "801160": "161 162 163 164", "801170": "171 172 173 174 175 176 177 178",
    "801180": "181 182", "801780": "192", "801790": "191 193 194",
    "801200": "202 203 204 205", "801210": "211 212 213 214 215", "801230": "231",
    "801740": "741 742 743 744", "801760": "751 752 761",
}
CATALOGUE_2014 = "https://test.demo.joinquant.com/help/api/plateData"
CATALOGUE_2021 = "https://tushare.pro/document/2?doc_id=181"


class PlainPickle(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected object {module}.{name}")


def metadata(path):
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        data=PlainPickle(f).load()
    return {r["order_book_id"]:r for r in data if r.get("type")=="INDX"}


def taxonomy_2021(html, stored):
    if not html.is_file():
        return pd.read_csv(stored, dtype={"index_code":str,"parent_code":str})
    source=pd.read_html(html,encoding="utf-8")[0]
    table=source.rename(columns={"指数代码":"index_code","一级行业":"parent_name","二级行业":"name","是否发布":"public",
                                 "行业代码":"industry_code","变动原因":"revision"})
    table["index_code"]=table["index_code"].astype(str).str.zfill(6)
    parent_map=table.loc[table["指数类别"].eq("一级行业")].set_index("parent_name").index_code.to_dict()
    selected=table.loc[table["指数类别"].eq("二级行业")].copy()
    selected["parent_code"]=selected["parent_name"].map(parent_map)
    result=selected[["index_code","parent_code","parent_name","name","public","industry_code","revision"]].copy()
    result["catalogue"]=CATALOGUE_2021
    result.to_csv(stored,index=False,encoding="utf-8-sig")
    return result


def taxonomy_2014(meta):
    rows=[]
    for parent,suffix_data in OLD_CATALOGUE.items():
        for part in suffix_data.split():
            code="801"+part
            rows.append({"index_code":code,"parent_code":parent,"parent_name":ERAS["SW2014"][2][parent],
                         "name":meta.get(code+".INDX",{}).get("symbol","").replace("申银万国指数-",""),
                         "public":1,"catalogue":CATALOGUE_2014})
    return pd.DataFrame(rows)


def band_align(bundle, key, cal):
    price=read_index(bundle,key).reindex(cal)
    valid=(price["close"].gt(0) & price["close"].shift().gt(0)
           & price["prev_close"].gt(0) & ((price["prev_close"]-price["close"].shift()).abs().le(0.0001)))
    valid.iloc[0]=False
    return price, (price["close"]/price["prev_close"]-1).where(valid)


def census(bundle, meta, era, catalogue):
    start,end,parents=ERAS[era]
    ref=read_index(bundle,MAIN_BROAD)
    cal=ref.loc[start:end].index
    r_market=band_align(bundle,MAIN_BROAD,cal)[1].iloc[1:]
    candidates, returns, amounts, volumes={}, {}, {}, {}
    for row in catalogue.to_dict(orient="records"):
        c=row["index_code"]
        key=c+".INDX"
        info=meta.get(key,{})
        entry=dict(row,era=era,hdf_dataset=key in bundle,
                   listed_date=info.get("listed_date"),delisted_date=info.get("de_listed_date"))
        if key not in bundle:
            candidates[c]=dict(entry,price_n=0,amount_n=0,volume_n=0,accepted=False,reason="no_HDF")
            continue
        raw,ret=band_align(bundle,key,cal)
        window=raw.loc[raw.close.gt(0)]
        fields={
            "price_n":int(ret.notna().sum()),"amount_n":int(raw.total_turnover.gt(0).sum()),
            "volume_n":int(raw.volume.gt(0).sum()),"first":window.index.min(),"last":window.index.max(),
        }
        accepted=bool(row["public"] and fields["price_n"]==len(cal)-1)
        candidates[c]=dict(entry,**fields,accepted=accepted,
                           reason="complete" if accepted else "not_published" if not row["public"] else "incomplete_return_history")
        if accepted:
            returns[c]=ret.iloc[1:]
            amounts[c]=raw["total_turnover"].where(raw.total_turnover.gt(0)).iloc[1:]
            volumes[c]=raw["volume"].where(raw.volume.gt(0)).iloc[1:]
    parents_price={k:band_align(bundle,k+".INDX",cal)[1].iloc[1:] for k in parents}
    parents_amount={k:band_align(bundle,k+".INDX",cal)[0].total_turnover.iloc[1:] for k in parents}
    return (pd.DataFrame(candidates.values()),pd.DataFrame(returns),pd.DataFrame(amounts),pd.DataFrame(volumes),
            pd.DataFrame(parents_price),pd.DataFrame(parents_amount),r_market)


def child_edges(ret, adj, cat):
    codes=list(ret.columns)
    left,right=np.triu_indices(len(codes),1)
    mapping=cat.set_index("index_code").parent_code
    dates=adj.dropna().index
    hist=adj.rolling(120,min_periods=90).quantile(.8).shift()
    ok=hist.notna().all(axis=1)&adj.notna().all(axis=1)
    value=(adj.loc[ok]>hist.loc[ok]).to_numpy(dtype=float)
    mean_value=value.mean(axis=0)
    actual=(value.T @ value)/len(value)
    return pd.DataFrame({
        "i":[codes[k] for k in left],"j":[codes[k] for k in right],
        "parent_i":mapping.loc[[codes[k] for k in left]].values,
        "parent_j":mapping.loc[[codes[k] for k in right]].values,
        "n":len(dates),"raw":ret.loc[dates].corr().to_numpy()[left,right],
        "adjusted":adj.loc[dates].corr().to_numpy()[left,right],
        "tail_n":len(value),"both_high":actual[left,right],
        "independence":mean_value[left]*mean_value[right],
    })


def group_coherence(ret, adj, amount, v, parents, parent_amount, mkt, frame):
    lookup=frame.set_index("index_code")
    groups=lookup.loc[list(ret)].groupby("parent_code").groups
    metrics, children, rows=[],[],[]
    for code,tickers in groups.items():
        l=list(tickers)
        p=parents[code]
        baskets=ret[l]
        n=baskets.shape[1]
        total=amount[l].sum(axis=1,min_count=n)
        total_v=v[l].sum(axis=1,min_count=n)
        adj_parent=residual(parents[[code]],mkt)[code]
        breadth=baskets.gt(0).mean(axis=1)
        within=baskets.quantile(.75,axis=1)-baskets.quantile(.25,axis=1)
        if n>=2:
            contributions=baskets.abs().max(axis=1)/baskets.abs().sum(axis=1,min_count=n)
        else:
            contributions=pd.Series(np.nan,index=breadth.index)
        divergence=p.gt(0)&breadth.lt(.5)
        rows.append(pd.DataFrame({
            "date":baskets.index,"parent":code,"children":n,"parent_return":p,"child_mean":baskets.mean(axis=1),
            "child_breadth":breadth,"child_interquartile_range":within,
            "biggest_child_absolute_contribution_share_eq":contributions,
            "covered_child_amount_over_parent":total/parent_amount[code],"child_total_volume":total_v,
        }).reset_index(drop=True))
        metrics.append({
            "parent":code,"n":len(p),"children":n,"parent_name":lookup.loc[l[0],"parent_name"],
            "parent_up_days":int(p.gt(0).sum()),"parent_up_and_child_minority_up_days":int(divergence.sum()),
            "median_child_iqr":within.median() if n>=2 else None,
            "median_top_child_abs_contribution_share_equal_weight":contributions.median() if n>=2 else None,
            "parent_vs_child_mean_raw_correlation":p.corr(baskets.mean(axis=1)),
            "parent_vs_child_mean_adjusted_correlation":adj_parent.corr(adj[l].mean(axis=1)),
            "median_child_amount_to_parent_amount":(total/parent_amount[code]).median(),
        })
        for sub in l:
            children.append({
                "code":sub,"parent":code,"name":lookup.loc[sub,"name"],
                "n":int(adj[sub].notna().sum()),"mean_return":ret[sub].mean(),
                "volatility":ret[sub].std(),"raw_parent_corr":ret[sub].corr(p),
                "adjusted_parent_corr":adj[sub].corr(adj_parent),
                "child_activity_parent_activity":np.log(amount[sub]/amount[sub].shift().rolling(60,min_periods=40).median())
                    .corr(np.log(parent_amount[code]/parent_amount[code].shift().rolling(60,min_periods=40).median())),
            })
    return pd.DataFrame(metrics),pd.DataFrame(children),pd.concat(rows,ignore_index=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",type=Path,default=Path.home()/".rqalpha-plus"/"bundle"/"indexes.h5")
    p.add_argument("--html",type=Path,default=ROOT/"inputs"/"sw2021_tushare_catalog.html")
    args=p.parse_args()
    dest=ROOT/"evidence"
    def save(name,frame):
        frame.to_csv(dest/f"{name}.csv",index=False,encoding="utf-8-sig",float_format="%.9g")
    cat21=taxonomy_2021(args.html,dest/"taxonomy_sw2021_l2.csv")
    meta=metadata(args.bundle.parent/"instruments.pk")
    cat14=taxonomy_2014(meta)
    tables={}
    summary={}
    with h5py.File(args.bundle,"r") as bundle:
        for era,cat in (("SW2014",cat14),("SW2021",cat21)):
            cover,r,a,v,parent,parent_amount,market=census(bundle,meta,era,cat)
            res=residual(r,market)
            edges=child_edges(r,res,cover)
            groups, child, internal=group_coherence(r,res,a,v,parent,parent_amount,market,cover)
            res_ok=res.dropna()
            other=edges.loc[~edges.parent_i.eq(edges.parent_j)]
            same=edges.loc[edges.parent_i.eq(edges.parent_j)]
            mask=internal.children.ge(2)&internal.parent_return.gt(0)
            discord=mask&internal.child_breadth.lt(.5)
            illustrative=internal.loc[discord].sort_values("parent_return",ascending=False).head(12)
            sample_cases=illustrative.merge(groups[["parent","parent_name"]],on="parent")
            def edge_stats(e):
                return {"pairs":len(e),"raw_median":e.raw.median(),"adjusted_median":e.adjusted.median(),
                        "both_upper_excess_pp":100*(e.both_high-e.independence).median()}
            info={
                "catalogue_listed":len(cover),"expected_class_count":104 if era=="SW2014" else 134,
                "accepted":len(r.columns),"mapped_parent_groups":len(groups),"multi_child_groups":int(groups.children.ge(2).sum()),
                "valid_return_days":len(r),"ret_with_all_amount_volume":int((a.notna()&v.notna()).all(axis=1).sum()),
                "market_adjusted_days":len(res_ok),"within_parent":edge_stats(same),"cross_parent":edge_stats(other),
                "parent_positive_multichild_industry_days":int(mask.sum()),
                "minority_child_up_days":int(discord.sum()),
            }
            summary[era]=info
            for name, view in {"l2_coverage":cover,"l2_relationships":edges,"l2_parent_summary":groups,
                               "l2_child_summary":child,"l2_internal_daily":internal,"l2_disagreement_cases":sample_cases}.items():
                if "era" not in view:
                    view.insert(0,"era",era)
                tables.setdefault(name,[]).append(view)
            print(era,info,flush=True)
    for name,views in tables.items():
        save(name,pd.concat(views,ignore_index=True))
    (dest/"l2_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    labels=list(summary)
    x=np.arange(len(labels))
    fig,ax=plt.subplots(figsize=(8.5,4.1))
    ax.bar(x-.19,[summary[e]["within_parent"]["adjusted_median"] for e in labels],width=.38,
           color="#276781",label="同一级母行业")
    ax.bar(x+.19,[summary[e]["cross_parent"]["adjusted_median"] for e in labels],width=.38,
           color="#c47755",label="不同一级母行业")
    ax.set(xticks=x,xticklabels=[f"{e} · {summary[e]['accepted']} 个二级" for e in labels],
           ylabel="调整中证全指后的相关中位数",title="二级行业在同一母行业内仍更同步")
    ax.axhline(0,color="#8ea2ac",lw=.8)
    ax.grid(axis="y",alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/"figures"/"l2_coherence.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()

