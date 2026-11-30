"""Candidate windows and independent numeric phenomenon markers, without stage fitting."""
import warnings
import numpy as np
import pandas as pd
from panel import KEY
from inherit import INHERITED

STAGES=["AB","BC","CD","DE","EF","FG","G","GH","HI"]
DEF={
"AB":"起点前63日，EPS中位数上升且价格变动绝对值≤3%",
"BC":"上涨段价格和EPS均上升，终点同机构盈利预测修正中位数>0",
"CD":"上涨段内收盘自局部高点回撤≥3%，随后重新收复该高点",
"DE":"上涨段内至少一次21日EPS下降、同期价格持平或上涨",
"EF":"终点仍有效的同财年EPS预测中位误差>0（预测减首次年报，事后配对）",
"FG":"终点后63日价格下降，第63日同机构盈利预测修正中位数<0",
"G":"终点后63个交易日内，至少一个完整5日价格跌幅≥10%",
"GH":"终点至后126日，价格与EPS中位数同时下降",
"HI":"终点后126日低点处预测误差<0，随后观察到20日窄幅且波动收缩"}
DIMS=["price","market","eps","annual_eps","revenue_yoy","profit_yoy","cash_assets","capex_assets",
      "assets_yoy","forecast","revision","error","relative_eps_error","guidance_error","up","multi5","max_streak","amount_x","eps_strict"]


def rate(a,b):
    return b/a-1 if a>0 and np.isfinite(b) else np.nan


def tests(prices,threshold):
    peak=prices[0]; active=False; count=0; first=-1
    for i,val in enumerate(prices[1:],1):
        if val>=peak:
            if active:
                count+=1
                if first<0: first=i
            active=False; peak=val
        elif val<=peak*(1-threshold): active=True
    return count, int(active), first


def marks(valid, condition):
    return int(bool(condition)) if valid else np.nan


def extremes(values,left,right,minimum=.8):
    seq=values[left:right+1]
    if not len(seq) or np.isfinite(seq).sum()<max(2,np.ceil(minimum*len(seq))): return -1,-1
    top=np.nanmax(seq)
    inds=np.flatnonzero(seq==top)
    return left+int(inds[0]),left+int(inds[-1])


def compare_cases(panel,private):
    import json
    all_days=pd.DatetimeIndex(panel.date.unique()).sort_values().to_numpy("datetime64[D]")
    idmap={s:i for i,s in enumerate(json.loads((private/"matrix"/"symbols.json").read_text()))}
    firms=np.load(private/"matrix"/"eps.npy",mmap_mode="r")
    old=pd.read_parquet(INHERITED/"candidates.parquet")
    cols=["candidate_id",*KEY,"name","episode_id","parent_candidate_id","frequency_group","path_label",
          "start_date","end_date","duration","methods","family_count","confirmed_method_count",
          "count_representative","nested","total_return","relative_return","left_boundary"]
    old=old[cols]
    internal=pd.read_parquet(INHERITED/"internal_summary.parquet")
    old=old.merge(internal,on="candidate_id",validate="1:1")
    trig=pd.read_parquet(INHERITED/"detections.parquet",columns=["candidate_id","first_cross_date","confirmation_date"])
    for col in ["first_cross_date","confirmation_date"]: trig[col]=pd.to_datetime(trig[col])
    old=old.merge(trig.groupby("candidate_id").agg(first_cross=("first_cross_date","min"),first_confirmation=("confirmation_date","min")),on="candidate_id",how="left",validate="1:1")
    groups=old.groupby(KEY)
    result=[]
    for num,(key,d) in enumerate(panel.groupby(KEY,sort=True)):
        d=d.sort_values("date").reset_index(drop=True)
        ds=d.date.dt.strftime("%Y-%m-%d").to_numpy(); where={day:i for i,day in enumerate(ds)}
        dates=d.date.to_numpy("datetime64[D]")
        offset=np.searchsorted(all_days,dates[0])
        memberships=pd.read_parquet(private/"rq"/"members"/(key[2]+".parquet"))
        which_set=np.searchsorted(memberships.effective.to_numpy("datetime64[D]"),dates,side="right")-1
        sets=[set(idmap[s] for s in members if s in idmap) for members in memberships.members]
        x={k:d[k].to_numpy(float) for k in d if k not in [*KEY,"date"]}
        n=len(d); p=x["price"]; e=x["eps"]
        logret=pd.Series(np.log(p)).diff()
        vol=logret.rolling(20).std()
        stable=((d.price.rolling(20).max()/d.price.rolling(20).min()-1)<=.10)&(vol<vol.shift(20))
        invalid=np.r_[0,np.cumsum(~d.valid_return.to_numpy(bool))]
        def observed(a,b):
            return 0<=a<=b<n and np.isfinite(p[a]) and np.isfinite(p[b]) and invalid[b+1]==invalid[a+1]
        for c in groups.get_group(key).itertuples(index=False):
            a,b=where[c.start_date],where[c.end_date]
            l,r=max(0,a-126),min(n-1,b+252)
            assert b-a==c.duration and observed(a,b) and abs(rate(p[a],p[b])-c.total_return)<1e-8
            rec={"candidate_id":c.candidate_id,"left":l,"start":a,"end":b,"right":r,"window_start":ds[l],"window_end":ds[r],
                 "before_days":a-l,"after_days":r-b,"eps_start":e[a],"eps_end":e[b],"eps_change":e[b]-e[a],
                 "eps_speed_21":(e[b]-e[a])*21/(b-a),"price_speed_21":np.log(p[b]/p[a])*21/(b-a),
                 "eps_n_start":x["n_eps"][a],"eps_n_end":x["n_eps"][b],"members_start":x["members"][a],
                 "members_end":x["members"][b],"forecast_n_end":x["n_forecast"][b],"error_n_end":x["n_error"][b],
                 "strict_eps_change":x["eps_strict"][b]-x["eps_strict"][a],
                 "gap_log":np.log(p[b]/p[a])-np.log(e[b]/e[a]) if e[a]>.1 and e[b]>.1 else np.nan}
            for name in ["annual_eps","revenue_yoy","profit_yoy","cash_assets","capex_assets","assets_yoy","forecast",
                         "up","multi5","amount_x"]:
                rec[name+"_change"]=x[name][b]-x[name][a]
            shared=sets[which_set[a]] & sets[which_set[b]] if min(which_set[a],which_set[b])>=0 else set()
            matched=np.array(sorted(shared),int)
            paired=firms[matched,offset+b]-firms[matched,offset+a]
            good_pair=paired[np.isfinite(paired)]
            rec["fixed_eps_n"]=len(good_pair)
            rec["fixed_eps_change"]=np.median(good_pair) if len(good_pair)>=max(3,len(shared)/2) else np.nan
            for name in ["forecast","revision","error","relative_eps_error","guidance_error","multi5","max_streak","up","amount_x"]:
                rec[name+"_end"]=x[name][b]
            pre=a-63; good=observed(pre,a)
            rec["pre63_return"]=rate(p[pre],p[a]) if good else np.nan
            rec["pre63_eps"]=e[a]-e[pre] if good else np.nan
            rec["AB"]=marks(good and np.isfinite(rec["pre63_eps"]),rec["pre63_eps"]>0 and abs(rec["pre63_return"])<=.03)
            rec["BC"]=marks(np.isfinite(rec["eps_change"]+rec["revision_end"]),p[b]>p[a] and rec["eps_change"]>0 and rec["revision_end"]>0)
            for t in [3,5,8]:
                completed,open_test,first=tests(p[a:b+1],t/100)
                rec["tests_"+str(t)]=completed
                if t==3:
                    rec["open_test"]=open_test;rec["first_recovery"]=ds[a+first] if first>=0 else None
            rec["CD"]=int(rec["tests_3"]>0)
            if b-a>=21:
                e0,e1=e[a:b-20],e[a+21:b+1]
                pair=np.isfinite(e0+e1)
                rec["DE"]=marks(pair.any(),np.any(pair&(e1<e0)&(p[a+21:b+1]>=p[a:b-20])))
            else:rec["DE"]=np.nan
            rec["EF"]=marks(np.isfinite(rec["error_end"]),rec["error_end"]>0)
            for h in [21,63,126,252]:
                end=b+h; usable=observed(b,end); tag=str(h)
                rec["post"+tag+"_return"]=rate(p[b],p[end]) if usable else np.nan
                rec["post"+tag+"_eps"]=e[end]-e[b] if usable else np.nan
                rec["post"+tag+"_low"]=np.min(p[b:end+1])/p[b]-1 if usable else np.nan
                if h in [63,126]:
                    rec["post"+tag+"_excess"]=(p[end]/p[b])/(x["market"][end]/x["market"][b])-1 if usable else np.nan
                    rec["post"+tag+"_capex"]=x["capex_assets"][end]-x["capex_assets"][b] if usable else np.nan
            if observed(b,b+63):
                drops=p[b+5:b+64]/p[b:b+59]-1
                j=int(np.argmin(drops)); worst=drops[j]
                rec.update(worst5=worst,worst5_date=ds[b+5+j],G=int(worst<=-.10))
                rev=x["revision"][b+63]
                rec["FG"]=marks(np.isfinite(rev),p[b+63]<p[b] and rev<0)
            else:rec.update(worst5=np.nan,worst5_date=None,G=np.nan,FG=np.nan)
            rec["GH"]=marks(np.isfinite(rec["post126_eps"]),rec["post126_return"]<0 and rec["post126_eps"]<0)
            rec.update(trough_date=None,stable_date=None,HI=np.nan,stable_lag=np.nan)
            if observed(b,b+126):
                trough=b+int(np.argmin(p[b:b+127])); rec["trough_date"]=ds[trough]
                # A full 63-session follow-up after the selected low is required for a binary absence.
                if observed(trough,trough+63):
                    which=np.flatnonzero(stable.to_numpy()[trough+20:trough+64])
                    if len(which):
                        j=trough+20+int(which[0]);rec.update(stable_date=ds[j],stable_lag=j-trough)
                    rec["HI"]=marks(np.isfinite(x["error"][trough]),x["error"][trough]<0 and len(which)>0)
            elo,ehi=extremes(e,l,r)
            plo,phi=extremes(p,l,r)
            rec["eps_peak_first"]=ds[elo] if elo>=0 else None
            rec["eps_peak_last"]=ds[ehi] if ehi>=0 else None
            rec["price_peak"]=ds[plo] if plo>=0 else None
            rec["peak_lag_min"]=elo-phi if elo>=0 and plo>=0 else np.nan
            rec["peak_lag_max"]=ehi-plo if elo>=0 and plo>=0 else np.nan
            result.append(rec)
        if num%150==0:print("windows",num,flush=True)
    return old.merge(pd.DataFrame(result),on="candidate_id",validate="1:1")

