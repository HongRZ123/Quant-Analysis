from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from history_scan import ROOT, read_index


DEFAULT_CLASSIFICATION = (Path(__file__).resolve().parents[3] / "data" / "citics_2019")
START, END = "2020-01-02", "2026-08-20"


def labelled_memberships(root):
    objects = sorted((root/"objects").glob("*.parquet"))
    if len(objects)!=1:
        raise ValueError("Expected the one catalogued dated CITICS membership object.")
    names, path = None, None
    for manifest in (root/"raw").rglob("manifest.json"):
        doc=json.loads(manifest.read_text(encoding="utf-8-sig"))
        if doc.get("method")=="get_industry_mapping" and doc.get("kwargs",{}).get("source")=="citics_2019":
            path=manifest.with_name("data.parquet")
            lookup=pd.read_parquet(path)[["first_industry_code","first_industry_name"]].drop_duplicates()
            names=dict(zip(lookup.first_industry_code.astype(str),lookup.first_industry_name))
            break
    if names is None:
        raise ValueError("Cannot label the dated CITICS roster.")
    dated=pd.read_parquet(objects[0])
    dated["industry"]=dated["industry"].astype(str)
    for key in ("start_date","cancel_date"):
        dated[key]=pd.to_datetime(dated[key])
    unclear = dated["start_date"].isna() | dated["cancel_date"].isna() | dated["cancel_date"].le(dated["start_date"])
    header={
        "source":"CITICS 2019 historical memberships","name_catalogue":"CITICS 2019 industry catalogue","name_catalogue_date":"2026-11-02",
        "records":len(dated),"ambiguous_interval_records":int(unclear.sum()),
        "symbols":dated.order_book_id.nunique(),"first_effective":str(dated.start_date.min().date()),
        "last_effective":str(dated.start_date.max().date()),
    }
    dated=dated.loc[~unclear & dated["industry"].isin(names)]
    return dated,names,header


def dates14(days):
    return np.asarray(days.strftime("%Y%m%d"),dtype=np.int64)*1_000_000


def positive(x):
    return np.isfinite(x) & (x>0)


def stock_data(bundle_path, members, known, start, end):
    with h5py.File(bundle_path/"indexes.h5","r") as indexes:
        market=read_index(indexes,"000985.XSHG").loc[start:end]
    days=market.index
    t = dates14(days)
    t_before=days[:-1].values
    names=sorted(members.industry.unique())
    codes_to_num={c:i+1 for i,c in enumerate(names)}
    grouped=members.groupby("order_book_id",sort=True)
    symbols=list(grouped.groups)
    size=(len(symbols),len(days)-1)
    membership=np.zeros(size,np.int16)
    ret=np.full(size,np.nan,np.float32)
    volume=np.full(size,np.nan,np.float32)
    prior_amount=np.full(size,np.nan,np.float32)
    stats={"symbols_in_quotes":0,"symbols_with_no_factor_key":0,"overlap_slots":0,
           "implausible_adjusted_quotes":0,"quotes_with_both_return_formulas":0,
           "abs_gap_over_2bp_factor_vs_prev_close":0,"ex_factor_change_events":0,
           "abs_gap_over_2bp_without_factor_change":0,"total_stock_return_obs_in_active":0}
    with h5py.File(bundle_path/"stocks.h5","r") as stocks,h5py.File(bundle_path/"ex_cum_factor.h5","r") as factors:
        for i,code in enumerate(symbols):
            records=grouped.get_group(code)
            for row in records.itertuples(index=False):
                lo=np.searchsorted(t_before,row.start_date.to_datetime64(),side="left")
                hi=np.searchsorted(t_before,row.cancel_date.to_datetime64(),side="left")
                k=codes_to_num[row.industry]
                existing=membership[i,lo:hi]
                conflict=(existing!=0)&(existing!=k)
                stats["overlap_slots"]+=int(conflict.sum())
                membership[i,lo:hi]=np.where(conflict,-1,k)
            if code not in stocks:
                continue
            stats["symbols_in_quotes"]+=1
            price=stocks[code][:]
            dates=price["datetime"]
            loc=np.searchsorted(t, dates)
            in_span=(loc<len(t))
            fit=np.where(in_span)[0]
            fit=fit[t[loc[fit]]==dates[fit]]
            if not len(fit):
                continue
            ix=loc[fit]
            close=np.full(len(days),np.nan)
            close[ix]=price["close"][fit]
            if code in factors:
                fac=factors[code][:]
                where=np.searchsorted(fac["start_date"],t,side="right")-1
                mul=np.ones(len(t))
                eligible=where>=0
                mul[eligible]=fac["ex_cum_factor"][where[eligible]]
            else:
                stats["symbols_with_no_factor_key"]+=1
                mul=np.ones(len(t))
            act = membership[i]>0
            ad=close*mul
            r=np.full(len(days)-1,np.nan)
            ok=positive(ad[1:])&positive(ad[:-1])
            r[ok]=ad[1:][ok]/ad[:-1][ok]-1
            extreme=np.abs(r)>1
            stats["implausible_adjusted_quotes"]+=int((extreme&act).sum())
            r[extreme]=np.nan
            prev=np.full(len(days),np.nan)
            prev[ix]=price["prev_close"][fit]
            v=np.full(len(days),np.nan)
            v[ix]=price["volume"][fit]
            not_traded=~positive(v[1:]) | ~positive(v[:-1])
            r[not_traded]=np.nan
            compared=act & np.isfinite(r) & positive(prev[1:])
            vendor=close[1:][compared]/prev[1:][compared]-1
            adjustment=~np.isclose(mul[1:],mul[:-1],rtol=1e-11)
            stats["ex_factor_change_events"]+=int((compared&adjustment).sum())
            stats["quotes_with_both_return_formulas"]+=int(compared.sum())
            diff=np.abs(r[compared]-vendor)>.0002
            stats["abs_gap_over_2bp_factor_vs_prev_close"]+=int(diff.sum())
            stats["abs_gap_over_2bp_without_factor_change"]+=int((diff & ~adjustment[compared]).sum())
            ret[i]=r
            volume[i]=v[1:]
            money=np.full(len(days),np.nan)
            money[ix]=price["total_turnover"][fit]
            prior_amount[i]=money[:-1]
            stats["total_stock_return_obs_in_active"]+=int((act & np.isfinite(r)).sum())
    m=(market.close/market.prev_close-1).iloc[1:]
    return days[1:],names,membership,ret,volume,prior_amount,m,stats


def portfolio_metrics(days, classes, groups, ret, vol, weight, market, names):
    rows=[]
    for k,code in enumerate(classes,1):
        include=(groups==k).any(axis=1)
        inside=groups[include]==k
        data=ret[include].astype(np.float64)
        available=inside&np.isfinite(data)
        used=available.sum(axis=0)
        total=inside.sum(axis=0)
        coverage=np.divide(used,total,out=np.full(len(days),np.nan),where=total!=0)
        price=np.where(available,data,np.nan)
        mean=np.divide(np.nansum(price,axis=0),used,out=np.full(len(days),np.nan),where=used!=0)
        positive_breadth=np.divide((price>0).sum(axis=0),used,out=np.full(len(days),np.nan),where=used!=0)
        valid_weight=available&positive(weight[include])
        w=np.where(valid_weight,weight[include],0).astype(np.float64)
        total_w=w.sum(axis=0)
        numerator=np.where(valid_weight,w*data,0)
        activity_weight=np.divide(numerator.sum(axis=0),total_w,out=np.full(len(days),np.nan),where=total_w!=0)
        absolute = np.abs(numerator)
        total_contrib=absolute.sum(axis=0)
        k5=min(5,absolute.shape[0])
        top=np.partition(absolute, -k5, axis=0)[-k5:].sum(axis=0)
        top5=np.divide(top,total_contrib,out=np.full(len(days),np.nan),where=total_contrib>0)
        equal_abs=np.where(available,np.abs(data),0)
        absolute_sum=equal_abs.sum(axis=0)
        top5eq=np.divide(np.partition(equal_abs,-k5,axis=0)[-k5:].sum(axis=0),absolute_sum,
                         out=np.full(len(days),np.nan),where=absolute_sum>0)
        var=np.nanquantile(price,[.25,.75],axis=0)
        trading_volume=np.where(available,vol[include],0).sum(axis=0)
        rows.append(pd.DataFrame({
            "date":days,"citics_code":code,"sector":names[code],"active_intervals":total,"valid_stock_returns":used,
            "positive_breadth":positive_breadth,"coverage":coverage,"members_with_lagged_amount":valid_weight.sum(axis=0),
            "equal_return":mean,"lagged_amount_proportion_return":activity_weight,"stock_return_iqr":var[1]-var[0],
            "top5_absolute_equal_weight_contribution_share":top5eq,
            "top5_absolute_lagged_amount_weight_contribution_share":top5,
            "valid_stocks_daily_volume":trading_volume,"market_return":market.to_numpy(),
        }))
    return pd.concat(rows,ignore_index=True)


def agenda(daily):
    usable=daily.coverage.ge(.9)&daily.valid_stock_returns.ge(10)
    typical=daily.loc[usable].copy()
    typical["up_but_minority"]=typical.lagged_amount_proportion_return.gt(0)&typical.positive_breadth.lt(.5)
    typical["positive_weighted"]=typical.lagged_amount_proportion_return.gt(0)
    typical["raw_opposed"]=typical.lagged_amount_proportion_return.mul(typical.equal_return).lt(0)
    typical["year"]=typical.date.dt.year
    cases=typical[typical.up_but_minority & typical.equal_return.lt(0)].sort_values("lagged_amount_proportion_return",ascending=False).head(15)
    overview=typical.groupby("sector").agg(
        industry_days=("date","size"),median_members=("valid_stock_returns","median"),
        med_coverage=("coverage","median"),positive_weighted=("positive_weighted","sum"),
        up_but_minority=("up_but_minority","sum"),raw_opposed=("raw_opposed","sum"),
        median_equal_top5=("top5_absolute_equal_weight_contribution_share","median"),
        median_amount_weight_top5=("top5_absolute_lagged_amount_weight_contribution_share","median"),
    )
    annual=typical.groupby("year").agg(n=("date","size"),weighted_up=("positive_weighted","sum"),
        breadth_disagree=("up_but_minority","sum"),median_equal_top5=("top5_absolute_equal_weight_contribution_share","median"),
        median_amount_weight_top5=("top5_absolute_lagged_amount_weight_contribution_share","median"))
    values={
        "groups":int(daily.sector.nunique()),"sample_dates":int(daily.date.nunique()),
        "all_industry_days":len(daily),"verified_industry_days":len(typical),
        "first":str(daily.date.min().date()),"last":str(daily.date.max().date()),
        "median_return_coverage":float(daily.coverage.median()),
        "valid_weighted_positive_industry_days":int(typical.positive_weighted.sum()),
        "weighted_positive_with_minority_up_industry_days":int(typical.up_but_minority.sum()),
        "equal_vs_amount_weight_opposite_days":int(typical.raw_opposed.sum()),
        "median_equal_top5":typical.top5_absolute_equal_weight_contribution_share.median(),
        "median_amount_weight_top5":typical.top5_absolute_lagged_amount_weight_contribution_share.median(),
    }
    return overview.reset_index(),annual.reset_index(),cases,values


def show_disagreement(daily, output):
    fig,ax=plt.subplots(figsize=(9,4.4))
    p=daily.loc[daily.coverage.ge(.9)&daily.valid_stock_returns.ge(10)]
    reduced=p.iloc[::max(1,len(p)//11000)]
    ax.scatter(reduced.positive_breadth*100,reduced.lagged_amount_proportion_return*100,s=7,c="#4193a4",alpha=.22,linewidths=0,rasterized=True)
    ax.axvline(50,color="#a85335",ls="--",lw=1)
    ax.axhline(0,color="#8a9aa4",lw=1)
    ax.set(xlabel="行业内实际上涨的股票比例（%）",ylabel="按上一日成交额加权的行业收益代理（%）",
           title="中信有效区间旁证 · 涨跌广度与加权收益")
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(output,dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--bundle-dir",type=Path,default=Path.home()/".rqalpha-plus"/"bundle")
    parser.add_argument("--industry",type=Path,default=DEFAULT_CLASSIFICATION)
    args=parser.parse_args()
    dest=ROOT/"evidence"
    dated, labels, original=labelled_memberships(args.industry)
    days, classes, active, stock_ret, vol, old_money, market, qc = stock_data(args.bundle_dir,dated,labels,START,END)
    daily=portfolio_metrics(days,classes,active,stock_ret,vol,old_money,market,labels)
    comparison,date_summary,cases,summary=agenda(daily)
    files={"citics_internal_daily":daily,"citics_internal_overview":comparison,
           "citics_internal_yearly":date_summary,"citics_internal_cases":cases}
    for name, frame in files.items():
        compression="gzip" if name=="citics_internal_daily" else None
        extension=".csv.gz" if compression else ".csv"
        frame.to_csv(dest/(name+extension),index=False,encoding="utf-8-sig",compression=compression,float_format="%.9g")
    result={"classification":original,"data_quality":qc,"result":summary}
    (dest/"citics_internal_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    show_disagreement(daily,ROOT/"figures"/"citics_internal_breadth.png")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()

