"""Build a normalized daily panel for the exact 567 inherited versioned series."""
from pathlib import Path
import json
import h5py
import warnings
import numpy as np
import pandas as pd
from observations import FUND, EXPECT, TRADE

HERE=Path(__file__).resolve().parent
from inherit import INHERITED

KEY=["version","level","code"]
DEN=[*FUND,*EXPECT,*TRADE]
DAILY=["price","market","amount_x","members","roster_live","filing_live",*DEN,"multi_count","max_streak"]
COUNT=["n_"+k for k in DEN]


def prices(bundle):
    def daily(h,code):
        df=pd.DataFrame(h[code][:])
        df.index=pd.to_datetime((df.datetime//1000000).astype(str),format="%Y%m%d")
        assert df.index.is_unique and df.index.is_monotonic_increasing
        return df
    parts=[]
    with h5py.File(bundle/"indexes.h5") as h:
        dates=daily(h,"000985.XSHG").index
        market=daily(h,"801003.INDX").close
        for r in pd.read_parquet(INHERITED/"price_coverage.parquet").itertuples(index=False):
            calendar=dates[(dates>=r.declared_start)&(dates<=r.declared_end)]
            quotes=daily(h,r.code+".INDX").reindex(calendar)
            closes=quotes.close.where(quotes.close.gt(0))
            parts.append(pd.DataFrame(dict(version=r.version,level=r.level,code=r.code,name=r.name,date=calendar,
                close=closes,market_close=market.reindex(calendar),amount=quotes.total_turnover.where(quotes.total_turnover.gt(0)),
                valid_return=closes.notna()&closes.shift().notna()&(quotes.prev_close-closes.shift()).abs().le(.0001))))
    p=pd.concat(parts,ignore_index=True)
    return p, pd.DatetimeIndex(p.date.unique()).sort_values().to_numpy("datetime64[D]")


def daily_panel(p,calendar,private):
    symbols=json.loads((private/"matrix"/"symbols.json").read_text())
    ids={s:i for i,s in enumerate(symbols)}
    raw={k:np.load(private/"matrix"/(k+".npy"),mmap_mode="r") for k in DEN}
    frames=[]
    for count,((ver,level,code),df) in enumerate(p.groupby(KEY,sort=True)):
        df=df.sort_values("date").reset_index(drop=True)
        days=df.date.to_numpy("datetime64[D]")
        indices=np.searchsorted(calendar,days)
        assert np.array_equal(calendar[indices],days) and np.all(np.diff(indices)==1)
        m=pd.read_parquet(private/"rq"/"members"/(code+".parquet")).sort_values("effective")
        slots=np.searchsorted(m.effective.to_numpy("datetime64[D]"),days,side="right")-1
        edges=np.flatnonzero(np.r_[True,np.diff(slots)!=0,True])
        panel=pd.DataFrame(np.nan,index=df.index,columns=DAILY+COUNT)
        panel["price"]=df.close/df.close.dropna().iloc[0]*100
        panel["market"]=df.market_close/df.market_close.dropna().iloc[0]*100
        panel["amount_x"]=df.amount/df.amount.shift().rolling(60,min_periods=20).median()
        for left,right in zip(edges[:-1],edges[1:]):
            step=slots[left]
            if step<0: continue
            snap=m.iloc[step]
            n=len(snap.members)
            if not n: continue
            names=np.array([ids[s] for s in snap.members if s in ids],dtype=int)
            if not len(names): continue
            loc=panel.index[left:right]
            panel.loc[loc,"members"]=n
            timely=(snap.created.to_datetime64().astype("datetime64[D]") < days[left:right])
            panel.loc[loc,"roster_live"]=timely.astype(float)
            for k in DEN:
                vals=raw[k][names,indices[left]:indices[right-1]+1]
                qty=np.isfinite(vals).sum(axis=0)
                enough=(qty>=2) if k in EXPECT else (qty>=max(3,np.ceil(n/2)))
                with warnings.catch_warnings(),np.errstate(all="ignore"):
                    warnings.simplefilter("ignore", RuntimeWarning)
                    if k=="streak": center=np.nanmax(vals,axis=0)
                    elif k in TRADE: center=np.nanmean(vals,axis=0)
                    else: center=np.nanmedian(vals,axis=0)
                panel.loc[loc,"n_"+k]=qty
                if k=="eps_strict": enough= enough & timely
                panel.loc[loc,k]=np.where(enough,center,np.nan)
                if k=="multi5": panel.loc[loc,"multi_count"]=np.where(enough,np.nansum(vals,axis=0),np.nan)
                if k=="streak": panel.loc[loc,"max_streak"]=np.where(enough,center,np.nan)
            panel.loc[loc,"filing_live"]=panel.loc[loc,"n_eps_strict"]/n
        panel=pd.concat([df[[*KEY,"date","valid_return"]],panel],axis=1)
        frames.append(panel)
        if count%100==0: print("series",count,flush=True)
    f=pd.concat(frames,ignore_index=True)
    f.to_parquet(private/"panel.parquet",index=False)
    return f

