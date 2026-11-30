"""Cross-episode descriptions and calendar controls independent of rally detection."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from cases import STAGES,DEF
from panel import KEY
from observations import symmetric


def nonoverlap(c):
    result=[]
    for _,g in c.loc[c.frequency_group.eq("主行情")&c.before_days.eq(126)&c.after_days.eq(252)].groupby(KEY):
        last=-1
        for row in g.sort_values(["right","left","candidate_id"]).itertuples():
            if row.left>last:
                result.append(row.candidate_id);last=row.right
    return c.candidate_id.isin(result)


def quantiles(values):
    s=pd.Series(values).dropna()
    v=s.quantile([.1,.25,.5,.75,.9]).to_list() if len(s) else [None]*5
    return dict(zip(["p10","p25","median","p75","p90"],v),valid=len(s))


def correlations(panel, private):
    facts=pd.read_parquet(private/"first_filings.parquet")
    qkeys=["order_book_id","q"]
    past=facts[qkeys+["capex","ocf","assets"]].copy();past.q+=1
    f=facts.merge(past,on=qkeys,suffixes=("","_prev"),how="left",validate="1:1")
    prior=facts[qkeys+["revenue","eps","profit"]].copy();prior.q+=4
    f=f.merge(prior,on=qkeys,suffixes=("","_py"),how="left",validate="1:1")
    for col in ["capex","ocf"]:
        single=f[col].where(f.season.eq(1),f[col]-f[col+"_prev"])
        f[col+"_next"]=single/f.assets_prev.where(f.assets_prev.gt(0))
    f["revenue_next"]=f.revenue/f.revenue_py.where(f.revenue_py.gt(0))-1
    f["earnings_next"]=f.eps-f.eps_py
    f["profit_next"]=symmetric(f.profit,f.profit_py)
    # Forward revenue and EPS are YTD. For strict economic time separation also compute the single quarter.
    for col in ["revenue","eps"]:
        previous=facts.set_index(qkeys)[col]
        def lag(n):
            ix=pd.MultiIndex.from_arrays([f.order_book_id,f.q-n],names=qkeys)
            return previous.reindex(ix).to_numpy()
        cur=f[col].where(f.season.eq(1),f[col]-lag(1))
        ago=f[col+"_py"].where(f.season.eq(1),f[col+"_py"]-lag(5))
        f[col+"_single_next"]=cur-ago if col=="eps" else cur/ago.where(ago.gt(0))-1
    outcomes=["capex_next","ocf_next","revenue_single_next","eps_single_next"]
    indexed={q:g.set_index("order_book_id")[outcomes] for q,g in f.groupby("q")}
    rows=[]
    for (version,level,code),d in panel.loc[panel.level.eq(1)].groupby(KEY):
        daily=d.sort_values("date").reset_index(drop=True)
        members=pd.read_parquet(private/"rq"/"members"/(code+".parquet"))
        periods=daily.date.dt.to_period("Q")
        for per,g in daily.groupby(periods):
            b=int(g.index[-1]); day=daily.date.iloc[b]
            if b<63 or (per.end_time.normalize()-day).days>9: continue
            if not daily.valid_return.iloc[b-62:b+1].all(): continue
            k=members.effective.searchsorted(day,side="right")-1
            target=per.year*4+per.quarter
            if k<0 or target not in indexed: continue
            stocks=list(members.members.iloc[k])
            z=indexed[target].reindex(stocks)
            vals=z.median().where(z.count()>=max(3,len(stocks)*.5))
            a=daily.iloc[b-63];v=daily.iloc[b]
            row={"version":version,"code":code,"quarter":str(per),"anchor":str(day.date()),
                "target_quarter":str(per+1),"members":len(stocks),"return63":v.price/a.price-1,
                "excess63":(v.price/a.price)/(v.market/a.market)-1,"prior_eps_change":v.eps-a.eps}
            row.update(vals.to_dict());row.update({"n_"+c:int(z[c].count()) for c in outcomes})
            rows.append(row)
    anchors=pd.DataFrame(rows)
    detail=[]
    for (q,scope),g in pd.concat([anchors.assign(scope="全部"),anchors.loc[anchors.return63>0].assign(scope="前季上涨"),
                                 anchors.loc[anchors.return63<0].assign(scope="前季下跌")]).groupby(["quarter","scope"]):
        for name in outcomes:
            pair=g[["excess63",name]].dropna()
            if len(pair)>=8 and pair.nunique().min()>1:
                detail.append(dict(quarter=q,scope=scope,measure=name,n=len(pair),rho=spearmanr(pair.iloc[:,0],pair.iloc[:,1]).statistic))
    detail=pd.DataFrame(detail)
    rng=np.random.default_rng(20261130);summary=[]
    for (kind,metric),g in detail.groupby(["scope","measure"]):
        g=g.sort_values("quarter")
        # Resample whole four-quarter blocks on a regular quarter axis, keeping missing quarters missing.
        idx=pd.PeriodIndex(g.quarter,freq="Q"); full=pd.period_range(idx.min(),idx.max(),freq="Q")
        rho=pd.Series(g.rho.to_numpy(),index=idx).reindex(full).to_numpy()
        n=len(rho); lengths=(n+3)//4
        starts=rng.integers(0,n,(1000,lengths))
        pick=((starts[:,:,None]+np.arange(4))%n).reshape(1000,-1)[:,:n]
        vals=np.nanmean(rho[pick],axis=1)
        summary.append({"scope":kind,"measure":metric,"quarters":len(g),"industry_quarters":int(g.n.sum()),
             "mean_rho":g.rho.mean(),"median_rho":g.rho.median(),"lo95":np.nanquantile(vals,.025),"hi95":np.nanquantile(vals,.975)})
    return anchors,detail,pd.DataFrame(summary)


def summarize(pr,out):
    tab=out/"tables"
    c=pd.read_parquet(tab/"cases.parquet")
    c["year"]=c.start_date.str[:4]
    metrics=["total_return","relative_return","eps_change","fixed_eps_change","annual_eps_change","strict_eps_change",
       "gap_log","peak_lag_min","peak_lag_max","eps_speed_21","price_speed_21","revenue_yoy_change","capex_assets_change",
       "forecast_change","error_end","relative_eps_error_end","guidance_error_end","revision_end","up_end","multi5_end",
       "max_streak_end","worst5","post21_return","post63_return","post126_return","post252_return","post126_low",
       "post126_eps","post126_capex","stable_lag"]
    flags=[];distributions=[]
    samples={"全部候选":c,"主行情":c.loc[c.frequency_group.eq("主行情")],"扩窗不重叠":c.loc[nonoverlap(c)],
             "多方法族":c.loc[c.family_count.ge(2)],"EPS覆盖八成":c.loc[(c.eps_n_start>=.8*c.members_start)&(c.eps_n_end>=.8*c.members_end)]}
    def describe(dim,label,g,dist):
        for k in STAGES:
            n=g[k].count(); hit=int(g[k].sum())
            flags.append(dict(dimension=dim,group=label,stage=k,total=len(g),valid=n,hit=hit,absent=n-hit,
                              missing=len(g)-n,share=hit/n if n else None))
        if dist:
            distributions.extend(dict(dimension=dim,group=label,measure=k,total=len(g),**quantiles(g[k])) for k in metrics)
    for name,g in samples.items():describe("口径",name,g,True)
    for key in ["version","level","year","frequency_group","path_label"]:
        for name,g in c.groupby(key):describe(key,str(name),g,True)
    for key,g in c.groupby(KEY):
        describe("series","/".join(map(str,key)),g,False)
    pd.DataFrame(flags).to_csv(tab/"phenomena.csv",index=False)
    pd.DataFrame(distributions).to_csv(tab/"distributions.csv",index=False)
    links=[]
    for name in ["全部候选","主行情","扩窗不重叠"]:
        g=samples[name]
        for a,b in combinations(STAGES,2):
            pair=g[[a,b]].dropna();links.append(dict(scope=name,left=a,right=b,valid=len(pair),
                both=int((pair[a].eq(1)&pair[b].eq(1)).sum()),left_only=int((pair[a].eq(1)&pair[b].eq(0)).sum()),
                right_only=int((pair[a].eq(0)&pair[b].eq(1)).sum()),neither=int((pair[a].eq(0)&pair[b].eq(0)).sum())))
    pd.DataFrame(links).to_csv(tab/"cooccurrence.csv",index=False)
    sens=[]
    for name,g in samples.items():
        for metric,cuts,sign in [("worst5",[.08,.1,.12],-1),("tests_3",[1],1),("tests_5",[1],1),
                                 ("tests_8",[1],1),("post126_low",[.1,.2,.3],-1),
                                 ("eps_change",[0,.02,.05],1),("fixed_eps_change",[0,.02,.05],1),
                                 ("strict_eps_change",[0,.02,.05],1)]:
            z=g[metric].dropna()
            for cut in cuts:
                hit=(sign*z >= cut) if metric not in ["eps_change","fixed_eps_change","strict_eps_change"] else z>cut
                sens.append(dict(scope=name,measure=metric,threshold=cut,valid=len(z),hits=int(hit.sum()),share=hit.mean()))
    pd.DataFrame(sens).to_csv(tab/"sensitivity.csv",index=False)
    panel=pd.read_parquet(pr/"panel.parquet")
    anchors,detail,assoc=correlations(panel,pr)
    for name,frame in [("calendar_controls",anchors),("quarter_correlations",detail),("forward_associations",assoc)]:
        frame.to_csv(tab/(name+".csv"),index=False)
    broker=pd.read_parquet(pr/"paired_broker_reports.parquet")
    guidance=pd.read_parquet(pr/"paired_company_guidance.parquet")
    by=[]
    for yr,z in broker.groupby("year"):
        by.append(dict(source="券商EPS",year=yr,records=len(z),issuers=z.order_book_id.nunique(),
                       **quantiles(z.error),positive=int(z.error.gt(0).sum()),negative=int(z.error.lt(0).sum())))
    for yr,z in guidance.groupby(guidance.target.dt.year):
        by.append(dict(source="公司预告归母净利",year=yr,records=len(z),issuers=z.order_book_id.nunique(),inside=int(z.inside.sum()),
                       **quantiles(z.guidance_error),positive=int(z.guidance_error.gt(0).sum()),negative=int(z.guidance_error.lt(0).sum())))
    pd.DataFrame(by).to_csv(tab/"expectation_pairs.csv",index=False)
    data=dict(series=panel.groupby(KEY).ngroups,candidates=len(c),daily=len(panel),main=len(samples["主行情"]),
              nonoverlap=len(samples["扩窗不重叠"]),eps=int(c.eps_change.count()),strict=int(c.strict_eps_change.count()),
              fixed=int(c.fixed_eps_change.count()),forecasts=int(c.forecast_end.count()),errors=int(c.error_end.count()),
              no_pre=int(c.before_days.lt(126).sum()),no_post=int(c.after_days.lt(252).sum()),
              broker_records=len(broker),broker_mature=int(broker.error.count()),broker_stocks=broker.order_book_id.nunique(),
              guidance_pairs=len(guidance),guidance_inside=int(guidance.inside.sum()),
              dates=[str(panel.date.min().date()),str(panel.date.max().date())])
    data.update(json.loads((pr/"matrix"/"complete.json").read_text()))
    (tab/"coverage.json").write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")

