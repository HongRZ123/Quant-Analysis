"""Prepare point-in-time, company-level observations in a local restricted cache."""
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
import pandas as pd

from acquire import END, FIELDS

KEY = ["order_book_id", "quarter", "info_date", "if_adjusted", "rice_create_tm"]
RENAME = dict(zip(FIELDS, ["eps", "revenue", "profit", "ocf", "capex", "assets", "shares"]))
FUND = ["eps", "annual_eps", "revenue_yoy", "profit_yoy", "cash_assets", "capex_assets", "assets_yoy", "eps_strict"]
EXPECT = ["forecast", "revision", "error", "relative_eps_error", "guidance_error"]
TRADE = ["up", "board", "multi5", "streak", "downboard"]
DAY = np.timedelta64(1, "D")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finite_ratio(a, b):
    return a.div(b.where(b > 0))


def symmetric(a, b):
    den = a.abs() + b.abs()
    return (2*(a-b)).div(den.where(den > 0))


def read_statements(root, rq, state, evidence):
    def obj(rec, cols):
        p = root / rec["file"].split("}/")[-1]
        if p.name not in evidence:
            evidence[p.name] = digest(p)
            assert evidence[p.name] == rec["sha256"]
        return pd.read_parquet(p, columns=cols).reset_index()
    parts = []
    for field in FIELDS:
        df = obj(state["pit_import"][field], ["info_date","if_adjusted","rice_create_tm",field])
        df = df.loc[df.if_adjusted.eq(0)].drop_duplicates(KEY)
        parts.append(df.set_index(KEY)[field])
    base = pd.concat(parts, axis=1).reset_index()
    recent = [obj(r, ["info_date","if_adjusted","rice_create_tm",*[k for k in FIELDS if k in r["columns"]]])
              for r in state["pit_recent"] if set(FIELDS).intersection(r["columns"])]
    early = [pd.read_parquet(p) for p in sorted((rq / "early").glob("*.parquet"))]
    raw = pd.concat([base, *early, *recent], ignore_index=True)
    raw = raw.loc[raw.if_adjusted.eq(0) & raw.info_date.le(END)].drop_duplicates()
    raw = raw.rename(columns=RENAME)
    raw["q"] = raw.quarter.str[:4].astype(int)*4 + raw.quarter.str[-1].astype(int)-1
    raw["period_end"] = pd.PeriodIndex(raw.quarter.str.upper(),freq="Q").end_time.normalize()
    raw = raw.loc[raw.info_date.ge(raw.period_end)].copy()
    keys=["order_book_id","q"]
    # Freeze the earliest own-period filing. Conflicting values on that date stay missing.
    first=raw.groupby(keys,sort=False).info_date.transform("min")
    raw=raw.loc[raw.info_date.eq(first)].copy()
    grouped=raw.groupby(keys,sort=False)
    vals=list(RENAME.values())
    conflicts=grouped[vals].nunique().gt(1)
    facts=grouped[["info_date","period_end","rice_create_tm",*vals]].first()
    facts["rice_create_tm"]=grouped.rice_create_tm.max()
    facts[vals]=facts[vals].mask(conflicts)
    facts=facts.reset_index()
    facts["year"]=facts.q//4
    facts["season"]=facts.q%4+1
    return facts, int(conflicts.sum().sum())


def make_financial_points(facts):
    keys=["order_book_id","q"]
    prev=facts[keys+["info_date","eps","revenue","profit","assets","ocf","capex","rice_create_tm"]].copy()
    prev.q+=4
    f=facts.merge(prev,on=keys,how="left",suffixes=("","_prior"),validate="1:1")
    ann=facts.loc[facts.season.eq(4),["order_book_id","year","info_date","rice_create_tm","eps","ocf","capex"]].copy()
    ann.year+=1
    f=f.merge(ann,on=["order_book_id","year"],how="left",suffixes=("","_fy"),validate="m:1")
    # An aggregate becomes usable only after all required legs are public.
    annual=f.season.eq(4)
    known=f.info_date_prior.le(f.info_date)&f.info_date_fy.le(f.info_date)
    for k in ["eps","ocf","capex"]:
        trailing=f[k]+f[k+"_fy"]-f[k+"_prior"]
        f[k+"_ttm"]=f[k].where(annual,trailing.where(known))
    prior_ok=f.info_date_prior.le(f.info_date)
    f["revenue_yoy"]=(finite_ratio(f.revenue,f.revenue_prior)-1).where(prior_ok)
    f["profit_yoy"]=symmetric(f.profit,f.profit_prior).where(prior_ok)
    f["assets_yoy"]=(finite_ratio(f.assets,f.assets_prior)-1).where(prior_ok)
    f["capex_assets"]=finite_ratio(f.capex_ttm,f.assets)
    f["cash_assets"]=finite_ratio(f.ocf_ttm,f.assets)
    f["vendor_ready"]=f[["rice_create_tm","rice_create_tm_prior","rice_create_tm_fy"]].max(axis=1)
    f.loc[annual,"vendor_ready"]=f.loc[annual,"rice_create_tm"]
    f["reported_eps"]=f.eps
    f["eps"]=f.eps_ttm
    return f


def expand(calendar, frame, col, *, date="info_date", stale=200, endcol="period_end", rank="q"):
    """Last known newest reporting period; same-date ties take latest period."""
    if frame.empty: return np.full(len(calendar),np.nan,np.float32)
    f=frame.sort_values([date,rank]).drop_duplicates(date,keep="last")
    f=f.loc[f[rank].ge(f[rank].cummax())]
    dates=f[date].to_numpy("datetime64[D]")
    at=np.searchsorted(dates,calendar,side="left")-1
    pos=at.clip(min=0)
    age=(calendar-f[endcol].to_numpy("datetime64[D]")[pos])/DAY
    return np.where((at>=0)&(age>=0)&(age<=stale),f[col].to_numpy(dtype=float)[pos],np.nan).astype("float32")


def make_matrices(folder, names, shape):
    folder.mkdir(parents=True,exist_ok=True)
    bank={}
    for k in names:
        bank[k]=np.lib.format.open_memmap(folder/(k+".npy"),mode="w+",dtype="float32",shape=shape)
        bank[k][:]=np.nan
    return bank


def price_matrices(bundle, calendar, symbols, bank):
    stamps=calendar.astype("datetime64[D]")
    with h5py.File(bundle/"stocks.h5") as prices:
        for i,s in enumerate(symbols):
            if s not in prices: continue
            q=prices[s][:]
            dates=pd.to_datetime((q["datetime"]//1000000).astype(str),format="%Y%m%d").to_numpy("datetime64[D]")
            at=np.searchsorted(stamps,dates)
            ok=at<len(stamps)
            ok[ok]=stamps[at[ok]]==dates[ok]
            slots=at[ok]; v=q[ok]
            eligible=(v["volume"]>0)&(v["prev_close"]>0)&(v["close"]>0)
            for name,field in [("board","limit_up"),("downboard","limit_down")]:
                bound=v[field]
                valid=eligible & np.isfinite(bound)&(bound>0) & (bound<10*v["prev_close"])
                valid &= (bound>v["prev_close"]) if name=="board" else (bound<v["prev_close"])
                hit=np.abs(v["close"]-bound)<0.005
                bank[name][i,slots]=np.where(valid,hit,np.nan)
            bank["up"][i,slots]=np.where(eligible,v["close"]>v["prev_close"],np.nan)
            a=np.asarray(bank["board"][i])
            finite=np.isfinite(a)
            k=np.arange(len(a))
            run=k-np.maximum.accumulate(np.where(a==1,-1,k))
            bank["streak"][i]=np.where(finite,run,np.nan)
            n=pd.Series(a).rolling(5,min_periods=5).sum().to_numpy()
            bank["multi5"][i]=np.where(np.isfinite(n),n>=2,np.nan)


def forecast_points(rq, facts, bundle, private):
    # T is matched to the explicit forecast year returned on company-report records.
    cols=["order_book_id","date","institute","fiscal_year","data_source","report_title","eps_t","eps_t1",
          "net_profit_t","net_profit_t1","rice_create_tm","create_tm"]
    fs=[]
    for file in sorted((rq/"forecasts").glob("*.parquet")):
        import pyarrow.parquet as pq
        if "fiscal_year" not in pq.ParquetFile(file).schema_arrow.names: continue
        fs.append(pd.read_parquet(file,columns=cols))
    base=pd.concat(fs,ignore_index=True)
    base=base.loc[base.data_source.eq(0)&base.date.le(END)&base.institute.notna()].drop_duplicates()
    def horizon(offset,suffix):
        z=base[["order_book_id","date","institute","report_title","fiscal_year","eps_"+suffix,"net_profit_"+suffix,"rice_create_tm"]].copy()
        z.columns=["order_book_id","date","institute","report_title","year","forecast","expected_profit","rice_create_tm"]
        z["year"]+=offset
        return z
    f=pd.concat([horizon(0,"t"),horizon(1,"t1")],ignore_index=True)
    f=f.loc[f.forecast.notna()&f.year.between(f.date.dt.year-1,f.date.dt.year+2)].copy()
    # In a single broker/day/year, prioritize the company's specific report and combine duplicate estimates.
    keys=["order_book_id","year","institute","date"]
    f=f.groupby(keys,as_index=False).agg(forecast=("forecast","median"),expected_profit=("expected_profit","median"),
        report_title=("report_title","first"),rice_create_tm=("rice_create_tm","max")).sort_values(keys)
    annual=facts.loc[facts.season.eq(4),["order_book_id","year","eps","profit","info_date"]].rename(columns={"eps":"actual_eps","profit":"actual_profit","info_date":"actual_date"})
    f=f.merge(annual,on=["order_book_id","year"],how="left",validate="m:1")
    f=f.loc[f.actual_date.isna()|f.date.lt(f.actual_date)].copy()
    group=f.groupby(keys[:-1]); last=group.expected_profit.shift(); prevdate=group.date.shift()
    f["revision"]=symmetric(f.expected_profit,last).where((f.date-prevdate).dt.days.le(366))
    f["error"]=f.forecast-f.actual_eps
    with h5py.File(bundle/"split_factor.h5") as splits:
        for sym, ix in f.groupby("order_book_id").groups.items():
            if sym not in splits: continue
            split=splits[sym][:]
            ds=(split["ex_date"][np.abs(split["split_factor"]-1)>1e-8]//1000000)
            if not len(ds): continue
            z=f.loc[ix]
            starts=z.date.dt.strftime("%Y%m%d").astype(int)
            ends=z.actual_date.fillna(pd.Timestamp(END)).dt.strftime("%Y%m%d").astype(int)
            changed=ds.searchsorted(ends,side="right")>ds.searchsorted(starts,side="right")
            f.loc[z.index[changed],"error"]=np.nan
    f["relative_eps_error"]=symmetric(f.forecast,f.actual_eps).where(f.error.notna())
    f.to_parquet(private/"paired_broker_reports.parquet",index=False)
    # Ex-post errors are isolated in named columns; no error enters a contemporaneous signal.
    z=f.groupby(["order_book_id","year","date"],as_index=False).agg(
        forecast=("forecast","median"),revision=("revision","median"),error=("error","median"),
        relative_eps_error=("relative_eps_error","median"),n_institutes=("institute","nunique"))
    return z


def guidance_points(root,state,facts,evidence,private):
    chunks=state["daily"]["public_guidance"]["chunks"]
    cols=["order_book_id","NOTICE_DATE","REPORT_DATE","PREDICT_FINANCE","PREDICT_AMT_LOWER","PREDICT_AMT_UPPER"]
    pieces=[]
    for rec in chunks:
        path=root/rec["file"].split("}/")[-1]
        evidence[path.name]=digest(path)
        assert evidence[path.name]==rec["sha256"]
        pieces.append(pd.read_parquet(path,columns=cols))
    g=pd.concat(pieces,ignore_index=True).drop_duplicates()
    g=g.loc[g.PREDICT_FINANCE.isin(["归属于上市公司股东的净利润","归属于母公司股东的净利润","归属母公司股东的净利润","归属于上市公司股东的净利润（元）"] )].copy()
    g["date"]=pd.to_datetime(g.NOTICE_DATE)
    g["target"]=pd.to_datetime(g.REPORT_DATE)
    g["q"]=g.target.dt.year*4+g.target.dt.quarter-1
    g=g.merge(facts[["order_book_id","q","info_date","profit"]],on=["order_book_id","q"],how="inner",validate="m:1")
    g=g.loc[g.date.lt(g.info_date)&g.info_date.le(END)&g.target.dt.is_quarter_end].copy()
    lo=g.PREDICT_AMT_LOWER;hi=g.PREDICT_AMT_UPPER
    g=g.loc[lo.notna()&hi.notna()].copy()
    g["lower"]=g[["PREDICT_AMT_LOWER","PREDICT_AMT_UPPER"]].min(axis=1)
    g["upper"]=g[["PREDICT_AMT_LOWER","PREDICT_AMT_UPPER"]].max(axis=1)
    g["inside"]=(g.profit>=g.lower)&(g.profit<=g.upper)
    g["guidance_error"]=symmetric((g.lower+g.upper)/2,g.profit)
    g.to_parquet(private/"paired_company_guidance.parquet",index=False)
    return g


def prepare(bundle,root,private,calendar):
    rq=private/"rq"
    for part in ["members","early","forecasts"]:
        if not (rq/part/"complete.json").is_file(): raise ValueError("Acquisition incomplete: "+part)
    state=json.loads((root/"factor_sources.json").read_text(encoding="utf-8-sig"))["records"]["update_state.json"]
    evidence={}
    facts,conflicts=read_statements(root,rq,state,evidence)
    facts.to_parquet(private/"first_filings.parquet",index=False)
    f=make_financial_points(facts)
    reports=forecast_points(rq,facts,bundle,private)
    guidance=guidance_points(root,state,facts,evidence,private)
    with h5py.File(bundle/"stocks.h5") as quotes: symbols=sorted(quotes.keys())
    idx={s:i for i,s in enumerate(symbols)}
    folder=private/"matrix"
    bank=make_matrices(folder,FUND+EXPECT+TRADE,(len(symbols),len(calendar)))
    price_matrices(bundle,calendar,symbols,bank)
    for sym,df in f.groupby("order_book_id",sort=False):
        if sym not in idx: continue
        i=idx[sym]
        for k in FUND:
            if k=="annual_eps":
                bank[k][i]=expand(calendar,df.loc[df.season.eq(4)],"reported_eps",stale=550)
            elif k=="eps_strict":
                strict=df.dropna(subset=["vendor_ready"]).copy()
                strict["ready"]=strict[["vendor_ready","info_date"]].max(axis=1).dt.normalize()
                bank[k][i]=expand(calendar,strict,"eps",date="ready")
            else: bank[k][i]=expand(calendar,df,k)
    years=pd.DatetimeIndex(calendar).year.to_numpy()
    for (sym,year),df in reports.groupby(["order_book_id","year"],sort=False):
        if sym not in idx: continue
        mask=years==year
        for k in ["forecast","revision","error","relative_eps_error"]:
            bank[k][idx[sym],mask]=expand(calendar[mask],df,k,date="date",rank="date",endcol="date",stale=120)
    for sym,df in guidance.groupby("order_book_id",sort=False):
        if sym not in idx: continue
        bank["guidance_error"][idx[sym]]=expand(calendar,df,"guidance_error",date="date",rank="q",endcol="date",stale=90)
    for arr in bank.values(): arr.flush()
    (folder/"symbols.json").write_text(json.dumps(symbols),encoding="utf-8")
    for part in ["members","early","forecasts"]:
        for path in (rq/part).glob("*.parquet"): evidence[part+"/"+path.name]=digest(path)
    for filename in ["stocks.h5","indexes.h5","split_factor.h5"]:
        evidence[filename]=digest(bundle/filename)
    (private/"input_hashes.json").write_text(json.dumps(evidence,indent=1),encoding="utf-8")
    record=dict(filings=len(facts),issuers=facts.order_book_id.nunique(),conflicting_values=conflicts,
                broker_stock_year_days=len(reports),guidance_pairs=len(guidance),cutoff=END)
    (folder/"complete.json").write_text(json.dumps(record,default=int),encoding="utf-8")
    return record

