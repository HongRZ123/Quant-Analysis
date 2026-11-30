"""Attach filing arrivals and study returns around dated same-broker revisions."""
import json
import h5py
import numpy as np
import pandas as pd
from panel import KEY
from statistics_tables import quantiles


def enrich(private, tables, bundle):
    daily=pd.read_parquet(private/"panel.parquet")
    c=pd.read_parquet(tables/"cases.parquet")
    facts=pd.read_parquet(private/"first_filings.parquet")
    calendar=pd.DatetimeIndex(daily.date.unique()).sort_values().to_numpy("datetime64[D]")
    symbols=json.loads((private/"matrix"/"symbols.json").read_text())
    imap={s:i for i,s in enumerate(symbols)}
    filing=np.zeros((len(symbols),len(calendar)),dtype=bool)
    fp=facts.loc[facts.order_book_id.isin(imap)]
    positions=calendar.searchsorted(fp.info_date.to_numpy("datetime64[D]"),side="right")
    valid=(positions<len(calendar)) & (fp.info_date.to_numpy("datetime64[D]")>=calendar[0]-np.timedelta64(6,"D"))
    filing[fp.order_book_id.map(imap).to_numpy()[valid],positions[valid]]=True
    for key,i in daily.groupby(KEY).groups.items():
        ix=np.array(i)
        g=daily.loc[ix]
        dates=g.date.to_numpy("datetime64[D]")
        offset=calendar.searchsorted(dates[0])
        m=pd.read_parquet(private/"rq"/"members"/(key[2]+".parquet"))
        idx=m.effective.to_numpy("datetime64[D]").searchsorted(dates,side="right")-1
        counts=np.full(len(ix),np.nan)
        cuts=np.flatnonzero(np.r_[True,np.diff(idx)!=0,True])
        for l,r in zip(cuts[:-1],cuts[1:]):
            if idx[l]<0: continue
            names=[imap[s] for s in m.members.iloc[idx[l]] if s in imap]
            counts[l:r]=filing[names,offset+l:offset+r].sum(axis=0)
        daily.loc[ix,"filers"]=counts
        mask=(c.version==key[0])&(c.level==key[1])&(c.code==key[2])
        cs=c.loc[mask]
        n=cs.start.to_numpy();e=cs.end.to_numpy()
        accum=np.r_[0,np.nancumsum(counts)]; coverage=np.r_[0,np.cumsum(np.isfinite(counts))]
        c.loc[mask,"filing_member_days"]=np.where(coverage[e+1]-coverage[n+1]==e-n,accum[e+1]-accum[n+1],np.nan)
        price=g.price.to_numpy(); eps=g.eps.to_numpy(); pred=g.forecast.to_numpy()
        datestr=g.date.dt.strftime("%Y-%m-%d").to_numpy(); year=g.date.dt.year.to_numpy()
        timings=[]
        for item in cs.itertuples():
            l,b,r=item.left,item.end,item.right
            def first(lo,hi,condition):
                picks=np.flatnonzero(condition)
                return lo+int(picks[0]) if len(picks) and hi>=lo else None
            ip=first(l,b,price[l:b+1]>=price[l]*1.05)
            ie=first(l,b,eps[l:b+1]>=eps[l]+.02)
            ixp=first(l,b,(pred[l:b+1]>=pred[l]+.02)&(year[l:b+1]==year[l]))
            fall=first(b,r,price[b:r+1]<=price[b]*.90)
            efall=first(b,r,eps[b:r+1]<=eps[b]-.02)
            timings.append([datestr[j] if j is not None else None for j in [ip,ie,ixp,fall,efall]]+
                           [ie-ip if ip is not None and ie is not None else np.nan,
                            efall-fall if fall is not None and efall is not None else np.nan])
        names=["price_rise_date","eps_rise_date","forecast_rise_date","price_drop_date","eps_drop_date","rise_lag","drop_lag"]
        for idx_col,col in enumerate(names): c.loc[mask,col]=[row[idx_col] for row in timings]
    c.to_parquet(tables/"cases.parquet",index=False)
    daily.to_parquet(tables/"daily.parquet",index=False)
    # One firm/date takes the median across institutions, same target fiscal year.
    f=pd.read_parquet(private/"paired_broker_reports.parquet",columns=["order_book_id","date","year","revision"])
    z=f.loc[f.year.eq(f.date.dt.year)].dropna(subset=["revision"]).groupby(["order_book_id","date"],as_index=False).revision.median()
    z=z.loc[z.revision.abs().ge(.05)&z.date.ge(pd.Timestamp(calendar[0]))]
    # Recompute the broad benchmark directly across classification changes.
    def quote_days(v):
        return pd.to_datetime((v["datetime"]//1000000).astype(str),format="%Y%m%d").to_numpy("datetime64[D]")
    def values(v):
        days=quote_days(v); a=np.full(len(calendar),np.nan); ii=calendar.searchsorted(days)
        good=(ii<len(calendar));good[good]=calendar[ii[good]]==days[good]
        good &= (v["close"]>0)&(v["prev_close"]>0)&(v["volume"]>0)
        a[ii[good]]=np.log(v["close"][good]/v["prev_close"][good])
        return a
    with h5py.File(bundle/"indexes.h5") as idxfile: broad=values(idxfile["801003.INDX"][:])
    records=[]
    with h5py.File(bundle/"stocks.h5") as quotes:
        for sym,g in z.groupby("order_book_id"):
            if sym not in quotes: continue
            v=values(quotes[sym][:]); excess=v-broad
            last=-100
            for row in g.sort_values("date").itertuples(index=False):
                pos=calendar.searchsorted(row.date.to_datetime64().astype("datetime64[D]"),side="right")
                if pos<=last+20 or pos<5 or pos+19>=len(calendar):continue
                last=pos
                rec={"stock":sym,"published":row.date,"event":str(calendar[pos]),"year":int(str(calendar[pos])[:4]),
                     "direction":"上调" if row.revision>0 else "下调","revision":row.revision}
                for k,i,j in [("pre5",pos-5,pos),("day1",pos,pos+1),("post5",pos,pos+5),("post20",pos,pos+20)]:
                    ix=excess[i:j];rec[k]=np.expm1(ix.sum()) if np.isfinite(ix).all() else np.nan
                records.append(rec)
    events=pd.DataFrame(records)
    events.to_parquet(private/"broker_revision_event_returns.parquet",index=False)
    rows=[]
    for (year,direction),g in pd.concat([events.assign(period="全期"),events.assign(period=events.year.astype(str))]).groupby(["period","direction"]):
        for k in ["pre5","day1","post5","post20"]:
            rows.append(dict(period=year,direction=direction,window=k,events=len(g),issuers=g.stock.nunique(),**quantiles(g[k])))
    pd.DataFrame(rows).to_csv(tables/"revision_returns.csv",index=False)

