from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_panel import INDUSTRIES
from structure import baseline_calendar, correlation_values, group_matrix, grouped_edges
from temporal import lag_matrices


ROOT = Path(__file__).resolve().parent
L1_2021 = dict(INDUSTRIES)
L1_2014 = {k: v for k, v in L1_2021.items() if k < "801950"}
L1_2014.update({"801020": "采掘", "801030": "化工", "801130": "纺织服装", "801200": "商业贸易",
                "801210": "休闲服务", "801730": "电气设备"})
L1_2014 = dict(sorted(L1_2014.items()))
L1_2003 = {key: L1_2014[key] for key in L1_2014 if key < "801710"}
L1_2003.update({
    "801040":"黑色金属", "801060":"建筑建材", "801070":"机械设备（旧）",
    "801090":"交运设备", "801100":"信息设备", "801190":"金融服务",
    "801210":"餐饮旅游", "801220":"信息服务",
})
L1_2003 = dict(sorted(L1_2003.items()))
ERAS = {
    "SW2003": ("2005-01-04", "2014-02-20", L1_2003),
    "SW2014": ("2014-02-21", "2021-12-10", L1_2014),
    "SW2021": ("2021-12-13", "2026-08-20", L1_2021),
}
REFERENCE = {
    "000985.XSHG": "中证全指", "000300.XSHG": "沪深300", "000905.XSHG": "中证500", "000852.XSHG": "中证1000",
    "000918.XSHG": "300成长", "000919.XSHG": "300价值", "000922.XSHG": "中证红利",
    "801001.INDX": "申万50", "801003.INDX": "申万A指", "801250.INDX": "申万制造",
    "801260.INDX": "申万消费", "801270.INDX": "申万投资", "801280.INDX": "申万服务",
    "931151.INDX": "光伏产业",
}
STABLE_BUSINESSES = {
    "金融": ["801780", "801790"], "医药": ["801150"], "食品家电": ["801110", "801120"],
    "建筑建材": ["801710", "801720"], "交通": ["801170"], "农林牧渔": ["801010"],
}
MAIN_BROAD = "000985.XSHG"
FIELDS = ("close","prev_close","total_turnover","volume")
PUBLIC_FROM = {
    "000985.XSHG":"2011-08-02","000300.XSHG":"2005-04-08","000905.XSHG":"2007-01-15",
    "000852.XSHG":"2014-10-17","000918.XSHG":"2008-01-21","000919.XSHG":"2008-01-21",
    "000922.XSHG":"2008-05-26","801003.INDX":"2004-09-21","931151.INDX":"2019-04-22",
}
SLICES = {"SW2003":("2008-01-01","2011-01-01"),"SW2014": ("2017-01-01", "2020-01-01"), "SW2021": ("2024-07-01",)}


def read_index(bundle, key):
    df = pd.DataFrame(bundle[key][:])
    dates = df.pop("datetime").astype("int64")
    if dates.max() > 10**10:
        dates = dates // 1_000_000
    df.index = pd.to_datetime(dates.astype(str), format="%Y%m%d")
    df.index.name = "date"
    if df.index.duplicated().any():
        raise ValueError(f"重复交易日 {key}")
    return df.sort_index()


def valid(a):
    return np.isfinite(a) & a.gt(0)


def era_panel(data, era):
    begin, end, members = ERAS[era]
    keys = {k: f"{k}.INDX" for k in members} | {k: k for k in REFERENCE}
    cal = data[MAIN_BROAD].loc[begin:end].index
    by_field = {
        field: pd.DataFrame({k: data[true][field].reindex(cal) for k, true in keys.items() if true in data})
        for field in FIELDS
    }
    close = by_field["close"]
    adjacent = valid(close) & valid(close.shift()) & valid(by_field["prev_close"])
    no_jump = (by_field["prev_close"] - close.shift()).abs().le(0.0001)
    by_field["ret"] = (close/by_field["prev_close"]-1).where(adjacent & no_jump)
    for key, released in PUBLIC_FROM.items():
        if key in by_field["ret"]:
            by_field["ret"].loc[:released,key] = np.nan
    by_field["prev_ok"] = (adjacent & no_jump)
    return cal, by_field


def residual(raw, market):
    mx = market.rolling(120, min_periods=90)
    slopes = raw.rolling(120, min_periods=90).cov(market).shift().div(mx.var().shift(), axis=0)
    mean = raw.rolling(120, min_periods=90).mean().shift()
    return raw - mean - slopes.mul(market-mx.mean().shift(), axis=0)


def corr_summary(lib):
    arr = correlation_values(lib.corr())
    finite = arr[np.isfinite(arr)]
    if not len(finite):
        return dict(median=None, q10=None,q90=None,negative=None)
    return dict(median=float(np.median(finite)),q10=float(np.quantile(finite,.1)),q90=float(np.quantile(finite,.9)),
                negative=float((finite<0).mean()))


def bootstrap(raw, adj, seed):
    rng = np.random.default_rng(seed)
    trim = len(raw)
    left = np.triu_indices(raw.shape[1], 1)
    draws = []
    width = 15
    blocks = (trim + width - 1)//width
    for i in range(199):
        starts = rng.integers(0, trim-width+1, size=blocks)
        chosen = (starts[:,None]+np.arange(width)).reshape(-1)[:trim]
        a = np.median(np.corrcoef(raw.iloc[chosen].to_numpy().T)[left])
        b = np.median(np.corrcoef(adj.iloc[chosen].to_numpy().T)[left])
        draws.append({"trial":i,"raw_median":a,"adjusted_median":b,"drop":a-b})
    return pd.DataFrame(draws)


def block_windows(raw, adj, width):
    frame = pd.concat({"raw":raw, "adj":adj},axis=1)
    rows = {"raw": [],"adj":[]}
    ends = []
    for start in range(0, len(frame)-width+1, width):
        sub = frame.iloc[start:start+width]
        if sub.isna().any(axis=None):
            continue
        rows["raw"].append((1+sub["raw"]).prod()-1)
        rows["adj"].append(sub["adj"].sum())
        ends.append(sub.index[-1])
    return {k:pd.DataFrame(vals, index=ends, columns=raw.columns) for k,vals in rows.items()}


def rank_transition(frame):
    x=frame.rank(axis=1, method="first", ascending=False)
    q=int(round(len(frame.columns)*.2))
    lead=x.le(q)
    bottom=x.gt(len(frame.columns)-q)
    a=lead.iloc[:-1].to_numpy()
    b=lead.iloc[1:].to_numpy()
    c=bottom.iloc[1:].to_numpy()
    return {"n":len(a),"top_q":q,"retention":float((a&b).sum()/a.sum()),
            "retain_independent":float((a.mean(axis=0)*b.mean(axis=0)).sum()/a.mean(axis=0).sum()),
            "top_to_bottom":float((a&c).sum()/a.sum()),
            "reverse_independent":float((a.mean(axis=0)*c.mean(axis=0)).sum()/a.mean(axis=0).sum())}


def pair_tails(adjusted, dates):
    h=adjusted.shift().rolling(120, min_periods=90)
    hi=adjusted.gt(h.quantile(.8))
    lo=adjusted.lt(h.quantile(.2))
    ready=h.count().ge(90).all(axis=1) & adjusted.notna().all(axis=1)
    selected=ready & adjusted.index.isin(dates)
    hot, cold = hi.loc[selected],lo.loc[selected]
    # Require the following exchange session to have the same valid history.
    future_ready = ready.shift(-1, fill_value=False)
    origin = selected & future_ready
    hot_t=hi.loc[origin]; hot_next=hi.shift(-1, fill_value=False).loc[origin]
    rows=[]
    for a,b in combinations(adjusted.columns,2):
        n=len(hot)
        both_high=(hot[a]&hot[b])
        both_low=(cold[a]&cold[b])
        opposite=(hot[a]&cold[b]) | (cold[a]&hot[b])
        rows.append({
            "i":a,"j":b,"tail_n":n,
            "upper_n":int(both_high.sum()),"lower_n":int(both_low.sum()),"opposite_n":int(opposite.sum()),
            "upper_rate":both_high.mean(),"lower_rate":both_low.mean(),"opposite_rate":opposite.mean(),
            "upper_base":hot[a].mean()*hot[b].mean(),"lower_base":cold[a].mean()*cold[b].mean(),
            "opposite_base":hot[a].mean()*cold[b].mean()+cold[a].mean()*hot[b].mean(),
        })
    lead=[]
    for a in adjusted:
        for b in adjusted:
            if a==b:
                continue
            gate=~hot_t[b]
            treatment=gate & hot_t[a]
            control=gate & ~hot_t[a]
            lead.append({"i":a,"j":b,"event_n":int(treatment.sum()),"base_n":int(control.sum()),
                         "next_upper_event":float(hot_next[b][treatment].mean()),"next_upper_base":float(hot_next[b][control].mean())})
    return pd.DataFrame(rows), pd.DataFrame(lead)


def scan_lag(adjusted, regime):
    days = {"next_1": adjusted.shift(-1),"next_5_sum":adjusted.rolling(5).sum().shift(-5),
            "next_21_sum":adjusted.rolling(21).sum().shift(-21)}
    reg = SLICES[regime]
    boundaries = np.searchsorted(np.asarray(reg,dtype="datetime64[ns]"), adjusted.index.values,side="right")
    view = {"all": np.ones(len(adjusted),dtype=bool)}
    for i in sorted(set(boundaries)):
        cond = pd.Series(boundaries==i,index=adjusted.index)
        view[f"segment_{i+1}"] = (cond & cond.shift(-21,fill_value=False)).to_numpy()
    rows=[]
    for part, gate in view.items():
        raw,partial,x,_=lag_matrices(adjusted,days,gate)
        for j,b in enumerate(adjusted.columns):
            for i,a in enumerate(adjusted.columns):
                if i!=j:
                    for k,h in enumerate(days):
                        rows.append({"segment":part,"i":a,"j":b,"horizon":h,"n":len(x),
                                     "uncontrolled":raw[j,i,k],"partial":partial[j,i,k]})
    return pd.DataFrame(rows)


def activity_scan(raw, market, amount, volume):
    relative=raw.sub(market,axis=0)
    total=amount.sum(axis=1,min_count=amount.shape[1])
    hist_amount=amount.shift().rolling(60,min_periods=40).median()
    hist_volume=volume.shift().rolling(60,min_periods=40).median()
    self_a=np.log(amount/hist_amount)
    self_v=np.log(volume/hist_volume)
    shares=amount.div(total,axis=0)
    metrics={"amount":self_a,"volume":self_v,"share_change":shares.diff()}
    rows=[]
    for name, x in metrics.items():
        for horizon in (0,1):
            yrel=relative.shift(-horizon)
            yact=x.shift(-horizon)
            both=pd.concat([x,yact,yrel,relative],axis=1).dropna()
            idx=both.index
            right_rel=yrel.loc[idx].to_numpy()
            right_act=yact.loc[idx].to_numpy()
            left_ax=x.loc[idx].to_numpy()
            left_rl=relative.loc[idx].to_numpy()
            k=raw.shape[1]
            act_corr=np.corrcoef(left_ax.T,right_act.T)[:k,k:]
            ret_corr=np.corrcoef(left_ax.T,right_rel.T)[:k,k:]
            price_act_corr=np.corrcoef(left_rl.T,right_act.T)[:k,k:]
            for i,a in enumerate(raw):
                for j,b in enumerate(raw):
                    rows.append({"measure":name,"horizon":horizon,"i":a,"j":b,"n":len(idx),
                        "activity_activity":act_corr[i,j],"activity_price":ret_corr[i,j],
                        "price_activity":price_act_corr[i,j]})
    market_amount=total.div(total.shift().rolling(60,min_periods=40).median())
    return pd.DataFrame(rows),market_amount,shares,self_a,self_v


def own_stats(raw, market, adj, amount, volume, share, self_a, self_v):
    rows=[]
    for code in raw:
        row={"code":code,"n":int(raw[code].count()),"drift_geometric_annual":float(np.expm1(np.log1p(raw[code]).mean()*244)),
             "mean_daily":raw[code].mean(),"vol_daily":raw[code].std(),"skew":raw[code].skew(),"kurtosis":raw[code].kurt(),
             "q05":raw[code].quantile(.05),"q95":raw[code].quantile(.95),"mean_market_up":raw.loc[market.gt(0),code].mean(),
             "mean_market_down":raw.loc[market.lt(0),code].mean(),
             "self_lag_1":adj[code].autocorr(1),"median_daily_amount":amount[code].median(),"median_daily_volume":volume[code].median(),
             "mean_amount_share":share[code].mean(),"amount_abs_return_corr":self_a[code].corr(raw[code].abs()),
             "volume_abs_return_corr":self_v[code].corr(raw[code].abs()),
             "amount_volume_relative_corr":self_a[code].corr(self_v[code])}
        v=raw[code].rolling(60,min_periods=50).std()
        row.update({"rolling_vol_p10":v.quantile(.1),"rolling_vol_p90":v.quantile(.9)})
        rows.append(row)
    return pd.DataFrame(rows)


def pair_table(raw, adj, alt, unified, tails):
    mat = {"raw":raw.corr(),"adjusted":adj.corr(),"csi300":alt.corr(),"sw_A":unified.corr()}
    rows=[]
    for a,b in combinations(raw.columns,2):
        rows.append({"i":a,"j":b,"n":len(raw),**{k:v.at[a,b] for k,v in mat.items()}})
    return pd.DataFrame(rows).merge(tails,on=["i","j"],validate="one_to_one")


def scopes(idx, state, market, amount, era):
    result={"all":np.ones(len(idx),dtype=bool)}
    boundaries=np.searchsorted(np.asarray(SLICES[era],dtype="datetime64[ns]"),idx.values,side="right")
    for i in sorted(set(boundaries)):
        result[f"segment_{i+1}"]=boundaries==i
    for tag,col in (("prior_trend","trend_state"),("prior_vol","vol_state")):
        for level in sorted(set(state[col])-{"unknown"}):
            result[f"{tag}_{level}"]=state.loc[idx,col].eq(level).to_numpy()
    liquidity=amount.shift()
    result["prior_activity_high"]=liquidity.loc[idx].gt(1).to_numpy()
    result["prior_activity_low"]=liquidity.loc[idx].le(1).to_numpy()
    result["market_up_ex_post"]=market.loc[idx].gt(0).to_numpy()
    result["market_down_ex_post"]=market.loc[idx].lt(0).to_numpy()
    for year in sorted(set(idx.year)):
        result[str(year)]=idx.year==year
    return result


def state_stats(raw, adjusted, state, market, amount, era):
    dates=adjusted.dropna().index
    rows=[]
    for part, condition in scopes(dates,state,market,amount,era).items():
        index=dates[condition]
        if len(index)<20:
            continue
        a,b=raw.loc[index],adjusted.loc[index]
        rows.append({"scope":part,"n":len(index),"first":index[0],"last":index[-1],
                     **{"raw_"+k:v for k,v in corr_summary(a).items()},
                     **{"adj_"+k:v for k,v in corr_summary(b).items()},
                     "median_iqr":float((b.quantile(.75,axis=1)-b.quantile(.25,axis=1)).median()),
                     "median_up_breadth":float(a.gt(0).mean(axis=1).median())})
    return pd.DataFrame(rows)


def style_scan(raw, adjusted, fields, market):
    factors={
        "size_small_minus_large":fields["ret"]["000905.XSHG"]-fields["ret"]["000300.XSHG"],
        "value_minus_growth":fields["ret"]["000919.XSHG"]-fields["ret"]["000918.XSHG"],
        "dividend_minus_market":fields["ret"]["000922.XSHG"]-market,
        "photovoltaic_theme_minus_market":fields["ret"]["931151.INDX"]-market,
    }
    rows=[]
    for label,f in factors.items():
        f=f.reindex(adjusted.index)
        for code in raw:
            idx=adjusted.index[adjusted[code].notna()&f.notna()]
            rows.append({"style":label,"code":code,"n":len(idx),
                        "raw_corr":raw[code].loc[idx].corr(f.loc[idx]),
                        "adjusted_corr":adjusted[code].loc[idx].corr(f.loc[idx])})
    return pd.DataFrame(rows)


def sector_groups(res, era):
    calendar=res.dropna().index
    rows,changes=[],[]
    periods={str(year):res.loc[calendar[calendar.year==year]] for year in set(calendar.year)}
    periods={"all":res.loc[calendar],**{k:periods[k] for k in sorted(periods) if len(periods[k])>=60}}
    old=None
    for part, subset in periods.items():
        groups=group_matrix(subset,.35)
        edges=grouped_edges(groups)
        if old is not None and part!="all":
            previous, prev_edges=old
            changes.append({"prev":previous,"period":part,"edges_prior":len(prev_edges),"edges_current":len(edges),
                            "same":len(prev_edges&edges),"jaccard":len(prev_edges&edges)/len(prev_edges|edges)})
        if part!="all":
            old=part,edges
        for g,members in groups.items():
            rows.extend({"period":part,"group":g,"code":code,"n":len(subset),"size":len(members)} for code in members)
    return pd.DataFrame(rows),pd.DataFrame(changes)


def cases(raw,adj,market,liquidity,era):
    raw_iqr=raw.quantile(.75,axis=1)-raw.quantile(.25,axis=1)
    arms=adj.abs()
    total=arms.sum(axis=1,min_count=adj.shape[1])
    concentration=arms.apply(lambda row:row.nlargest(3).sum(),axis=1)/total
    categories={"market_up":market.idxmax(),"market_down":market.idxmin(),
                "quiet_market_dispersion":raw_iqr.where(market.abs().le(.005)).idxmax(),
                "max_residual_concentration":concentration.idxmax(),"total_amount_peak":liquidity.idxmax()}
    rows=[]
    for label,idx in categories.items():
        day=raw.loc[idx]
        rows.append({"case":label,"date":idx,"market":market.at[idx],"raw_iqr":raw_iqr.at[idx],
                     "positive_industries":int(day.gt(0).sum()),"amount_ratio":liquidity.at[idx],
                     "absolute_residual_top3_share":concentration.at[idx],"max_code":day.idxmax(),
                     "max_return":day.max(),"min_code":day.idxmin(),"min_return":day.min()})
    return pd.DataFrame(rows)


def comparable_groups(raw, adj, era):
    groups = dict(STABLE_BUSINESSES)
    if era == "SW2003":
        groups.update({"金融":["801190"],"建筑建材":["801060"]})
    a=pd.DataFrame({k:raw[v].mean(axis=1) for k,v in groups.items()})
    b=pd.DataFrame({k:adj[v].mean(axis=1) for k,v in groups.items()})
    ma,mb=a.corr(),b.corr()
    return pd.DataFrame([{"i":i,"j":j,"n":len(a),"raw":ma.at[i,j],"adjusted":mb.at[i,j]}
                         for i,j in combinations(a.columns,2)])


def report_figures(summary, annual, coverage, out):
    fig,ax=plt.subplots(figsize=(10.5,4.2))
    for era,color in (("SW2003","#3d806e"),("SW2014","#256b86"),("SW2021","#a05442")):
        show=annual.loc[annual.era.eq(era)&annual.scope.str.fullmatch(r"\d{4}")]
        ax.plot(show.scope.astype(int),show.raw_median,"o-",color=color,label=f"{era} 原始")
        ax.plot(show.scope.astype(int),show.adj_median,"o--",color=color,alpha=.75,label=f"{era} 调整后")
    ax.set(ylabel="行业对相关中位数",xlabel="制度段内的自然年",title="共同市场成分跨年变化，分类断点不连线")
    ax.axvline(2014,ls=":",color="#aeb9c2")
    ax.axvline(2021.5,ls=":",color="#aeb9c2")
    ax.grid(alpha=.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(out/"long_market_regimes.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def longest_run(validity):
    runs = validity.astype(int).groupby((~validity).cumsum()).cumsum()
    if not runs.any():
        return 0,None,None
    n=int(runs.max())
    end=runs.idxmax()
    k=runs.index.get_loc(end)
    return n,runs.index[k-n+1],end


def inventory(bundle, data, old_path):
    rows=[]
    old=h5py.File(old_path,"r") if old_path.is_file() else None
    try:
        sources={"new":bundle}
        if old is not None:
            sources["old"]=old
        for label, handle in sources.items():
            cal=read_index(handle,MAIN_BROAD).index
            codes=[key for key in handle.keys() if key.startswith("801") or key in REFERENCE]
            for key in codes:
                r=(data[key] if label=="new" and key in data else read_index(handle,key))
                a=r.reindex(cal)
                price=valid(a.close)
                amount=valid(a.total_turnover)
                volume=valid(a.volume)
                recorded=price[price]
                n, start, end=longest_run(price)
                numeric=key.split(".")[0]
                rows.append({"bundle":label,"key":key,"name_sw2003":L1_2003.get(numeric),"name_sw2014":L1_2014.get(numeric),
                             "name_sw2021":L1_2021.get(numeric),"reference_name":REFERENCE.get(key),
                             "first_record":r.index.min(),"last_record":r.index.max(),"rows":len(r),"price_days":int(price.sum()),
                             "amount_days":int(amount.sum()),"volume_days":int(volume.sum()),
                             "missing_within_price_span":int((~price.loc[recorded.index[0]:recorded.index[-1]]).sum()) if len(recorded) else None,
                             "longest_price_days":n,"longest_start":start,"longest_end":end,
                             "joint_longest_days":longest_run(price&amount&volume)[0],
                             "fields":" ".join(r.columns)})
    finally:
        if old is not None:
            old.close()
    return pd.DataFrame(rows)


def source_break_audit(data):
    sw=data["801003.INDX"]["total_turnover"]
    market=data[MAIN_BROAD]["total_turnover"]
    rows=[]
    for regime,(first,last,selected) in ERAS.items():
        for name, basket in (("matched_version",selected),("backcast_2021_combination",L1_2021)) if regime=="SW2014" else (("matched_version",selected),):
            amount=pd.DataFrame({c:data[f"{c}.INDX"]["total_turnover"] for c in basket}).loc[first:last]
            s=amount.sum(axis=1,min_count=len(basket))
            for base,denom in (("sw_A",sw),("CSI_all_share",market.loc["2011-08-03":])):
                x=(s/denom).dropna()
                rows.append({"era":regime,"basket":name,"denom":base,"n":len(x),"min":x.min(),
                             "median":x.median(),"max":x.max(),"over_100_n":int(x.gt(1.000001).sum()),
                             "pct_close_to_one_1pct":float(x.between(.99,1.01).mean())})
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--bundle",type=Path,default=Path.home()/".rqalpha-plus"/"bundle"/"indexes.h5")
    parser.add_argument("--old",type=Path,default=(Path.home() / ".rqalpha" / "bundle" / "indexes.h5"))
    ns=parser.parse_args()
    out=ROOT/"evidence"
    out.mkdir(exist_ok=True)
    (ROOT/"figures").mkdir(exist_ok=True)
    tables={}
    def put(name,frame):
        frame.to_csv(out/f"{name}.csv",index=False,encoding="utf-8-sig",float_format="%.9g")
    with h5py.File(ns.bundle,"r") as b:
        keys=set(REFERENCE)|{f"{c}.INDX" for c in set(L1_2003)|set(L1_2014)|set(L1_2021)}
        data={key:read_index(b,key) for key in keys if key in b}
        put("pc_index_catalog",inventory(b,data,ns.old))
    audit=source_break_audit(data)
    put("classification_amount_reconciliation",audit)
    summary={}
    for e,(first,last,members) in ERAS.items():
        cal,f=era_panel(data,e)
        r=f["ret"][list(members)]
        main_ref="801003.INDX" if e=="SW2003" else MAIN_BROAD
        m=f["ret"][main_ref]
        a=f["total_turnover"][list(members)]
        v=f["volume"][list(members)]
        keep=r.notna().all(axis=1)&m.notna()
        r,m,a,v=r.loc[keep],m.loc[keep],a.loc[keep],v.loc[keep]
        adj=residual(r,m)
        ref=residual(r,f["ret"]["000300.XSHG"].reindex(r.index))
        unified=residual(r,f["ret"]["801003.INDX"].reindex(r.index))
        dates=adj.dropna().index.intersection(ref.dropna().index)
        tail,diff=pair_tails(adj,dates)
        at,liq,share,sa,sv=activity_scan(r,m,a,v)
        groups,changes=sector_groups(adj,e)
        windows=[]
        for n in (1,5,21):
            blocks=block_windows(r,adj,n)
            for base, frame in blocks.items():
                windows.append({"width":n,"basis":base,"n_blocks":len(frame),
                                **{f"corr_{k}":v for k,v in corr_summary(frame).items()},
                                **rank_transition(frame)})
        scalars={"era":e,"industries":len(members),"first_level_date":first,"last":last,
                 "calendar_days":len(cal),"price_n":len(r),"adjusted_n":len(dates),
                 "common_price_amount_volume":int((valid(a)&valid(v)).all(axis=1).sum()),
                 "raw":corr_summary(r.loc[dates]),"adjusted":corr_summary(adj.loc[dates]),
                 "primary_broad":main_ref,"alt_CSI300":corr_summary(ref.loc[dates]),
                 "unified_sw_A":corr_summary(unified.loc[dates])}
        summary[e]=scalars
        views={
            "long_pair":pair_table(r.loc[dates],adj.loc[dates],ref.loc[dates],unified.loc[dates],tail),
            "long_directional_tail":diff,
            "long_lag":scan_lag(adj,e),
            "long_activity":at,
            "long_own":own_stats(r,m,adj,a,v,share,sa,sv),
            "long_state":state_stats(r,adj,baseline_calendar(m),m,liq,e),
            "long_scales":pd.DataFrame(windows),
            "long_groups":groups,"long_group_changes":changes,
            "long_styles":style_scan(r,adj,f,m),
            "long_cases":cases(r,adj,m,liq,e),
            "long_stable_group_pair":comparable_groups(r.loc[dates],unified.loc[dates],e),
            "long_bootstrap":bootstrap(r.loc[dates],adj.loc[dates],20261124+(len(members))),
        }
        for name,frame in views.items():
            frame.insert(0,"era",e)
            tables.setdefault(name,[]).append(frame)
        print(e,scalars,flush=True)
    for name,frames in tables.items():
        put(name,pd.concat(frames,ignore_index=True))
    report_figures(summary,pd.concat(tables["long_state"],ignore_index=True),audit,ROOT/"figures")
    (out/"long_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()


