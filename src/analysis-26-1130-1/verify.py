"""Reconcile every chart shard and sample raw financial and limit observations."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import orjson
import pandas as pd
from cases import STAGES
from panel import KEY,prices,HERE
from inherit import INHERITED

def check(private,out,bundle=None):
    tab=out/"tables"; ds=pd.read_parquet(tab/"daily.parquet");cs=pd.read_parquet(tab/"cases.parquet")
    daily=ds.groupby(KEY,sort=True);cases=cs.groupby(KEY,sort=True)
    rel=pd.read_parquet(INHERITED/"interval_relationships.parquet")
    det=pd.read_parquet(INHERITED/"detections.parquet")
    ids=set(cs.candidate_id)
    assert len(cs)==len(ids)==51398 and len(daily)==567
    assert set(rel.candidate_a)|set(rel.candidate_b)<=ids and set(det.candidate_id)==ids
    assert ds.duplicated([*KEY,"date"]).sum()==0
    assert np.allclose(cs.relative_return, pd.read_parquet(INHERITED/"candidates.parquet").set_index("candidate_id").relative_return.loc[cs.candidate_id],equal_nan=True)
    inf=json.loads((tab/"atlas_manifest.json").read_text()); edge_count=0;triggers=0; daily_nums=0;case_nums=0
    for number,(key,d) in enumerate(daily):
        group=cases.get_group(key);tag=f"s{number:03}.js";b=(out/"assets"/tag).read_bytes()
        assert hashlib.sha256(b).hexdigest()==inf[tag]["sha256"]
        raw=gzip.decompress(base64.b64decode(b.split(b'"')[-2],validate=True))
        assert hashlib.sha256(raw).hexdigest()==inf[tag]["payload_sha256"]
        obj=orjson.loads(raw)
        for frame,sect,ignored in [(d,"days",KEY),(group,"cases",KEY+["name"])]:
            for k in frame.columns.difference(ignored):
                vs=obj[sect][k]; col=frame[k]
                if pd.api.types.is_numeric_dtype(col):
                    assert np.array_equal(col.to_numpy(float),np.array(vs,dtype=float),equal_nan=True),(key,k)
                    if sect=="days":daily_nums+=len(vs)
                    else:case_nums+=len(vs)
                elif pd.api.types.is_datetime64_any_dtype(col):
                    assert col.dt.strftime("%Y-%m-%d").where(col.notna(),None).tolist()==vs
                else: assert col.where(col.notna(),None).tolist()==vs
        a=group.start.to_numpy();b=group.end.to_numpy();px=d.price.to_numpy()
        assert np.allclose(px[b]/px[a]-1,group.total_return)
        assert np.allclose(d.eps.to_numpy()[b]-d.eps.to_numpy()[a],group.eps_change,equal_nan=True)
        assert np.array_equal(d.date.iloc[a].dt.strftime("%Y-%m-%d").to_numpy(),group.start_date)
        for stage in STAGES: assert set(group[stage].dropna().unique())<={0,1}
        edge_count+=len(obj["relations"]);triggers+=len(obj["triggers"]["method"])
    assert edge_count==len(rel) and triggers==len(det)
    assert cs.loc[cs.after_days.lt(63),["G","FG","worst5"]].isna().all().all()
    assert cs.loc[cs.duration.lt(21),"DE"].isna().all() and cs.loc[cs.after_days.lt(126),"GH"].isna().all()
    assert cs.loc[cs.error_end.isna(),"EF"].isna().all()
    assert ((ds.n_eps<=ds.members)|ds.members.isna()).all()
    assert ds.loc[(ds.roster_live<1)|(ds.n_eps_strict<3),"eps_strict"].isna().all()
    flags=pd.read_csv(tab/"phenomena.csv");assert (flags.hit+flags.absent+flags.missing==flags.total).all()
    corp=pd.read_parquet(private/"paired_company_guidance.parquet")
    assert (corp.date<corp.info_date).all() and corp.info_date.max()<=pd.Timestamp("2026-08-20")
    br=pd.read_parquet(private/"paired_broker_reports.parquet")
    assert (br.actual_date.isna()|(br.actual_date>br.date)).all()
    checkrow=br[(br.order_book_id=="000060.XSHE")&(br.institute=="华创证券")&(br.date=="2024-08-28")&(br.year==2024)]
    assert len(checkrow)==1 and abs(checkrow.iloc[0].error+.0187)<1e-5
    controls=pd.read_csv(tab/"calendar_controls.csv")
    assert all(pd.Period(y,"Q")==pd.Period(x,"Q")+1 for x,y in zip(controls.quarter,controls.target_quarter))
    facts=pd.read_parquet(private/"first_filings.parquet")
    lookup=facts.set_index(["order_book_id","q"]).sort_index()
    idx={sym:g.sort_values("q") for sym,g in facts.groupby("order_book_id")}
    # Independent date-as-of lookup, using filing legs as reported, not the stock matrices.
    fin_checked=0;trade_checked=0; maxdiff=0
    sample=ds.loc[ds.eps.notna()].sample(45,random_state=31130)
    for row in sample.itertuples(index=False):
        date=row.date;m=pd.read_parquet(private/"rq"/"members"/(row.code+".parquet"))
        members=m.loc[m.effective<=date].iloc[-1].members
        eps=[]
        for sym in members:
            if sym not in idx:continue
            visible=idx[sym].loc[idx[sym].info_date.lt(date)]
            if visible.empty:continue
            q=visible.iloc[-1]
            if (date-q.period_end).days>200:continue
            if q.season==4: value=q.eps
            else:
                fy=(sym,(q.year-1)*4+3);py=(sym,q.q-4)
                if fy not in lookup.index or py not in lookup.index:continue
                v1=lookup.loc[fy];v2=lookup.loc[py]
                if v1.info_date>q.info_date or v2.info_date>q.info_date:continue
                value=q.eps+v1.eps-v2.eps
            if np.isfinite(value):eps.append(value)
        assert len(eps)==row.n_eps,(row.code,date,len(eps),row.n_eps)
        diff=abs(np.median(eps)-row.eps);assert diff<2e-6
        maxdiff=max(maxdiff,diff);fin_checked+=1
    if bundle:
        q,calendar=prices(bundle)
        q=q.sort_values(KEY+["date"]);d=ds.sort_values(KEY+["date"])
        assert np.array_equal(q.date.to_numpy(),d.date.to_numpy())
        normalized=q.close/q.groupby(KEY).close.transform("first")*100
        assert np.allclose(normalized,d.price,equal_nan=True)
        assert np.array_equal(q.valid_return,d.valid_return)
        with h5py.File(bundle/"stocks.h5") as h:
            for row in sample.iloc[:20].itertuples(index=False):
                date=row.date;pos=np.searchsorted(calendar,np.datetime64(date,"D"))
                m=pd.read_parquet(private/"rq"/"members"/(row.code+".parquet"))
                syms=m.loc[m.effective<=date].iloc[-1].members
                want=np.array(pd.DatetimeIndex(calendar[pos-4:pos+1]).strftime("%Y%m%d"),dtype="int64")*1000000
                hit=0;qty=0
                for sym in syms:
                    if sym not in h:continue
                    quotes=h[sym][:];at=quotes["datetime"].searchsorted(want)
                    if np.any(at>=len(quotes)) or not np.array_equal(quotes["datetime"][at],want):continue
                    b=quotes[at]
                    good=(b["volume"]>0)&(b["close"]>0)&(b["prev_close"]>0)&(b["limit_up"]>b["prev_close"])&(b["limit_up"]<b["prev_close"]*10)
                    if not good.all():continue
                    qty+=1;hit+=int((np.abs(b["close"]-b["limit_up"])<.005).sum()>=2)
                assert qty==row.n_multi5
                if qty>=max(3,len(syms)/2):assert abs(hit/qty-row.multi5)<2e-6
                trade_checked+=1
    size=(out/"Report.html").stat().st_size
    audit=dict(candidates=len(cs),series=len(daily),daily_rows=len(ds),relationships=edge_count,detections=triggers,
             daily_numeric_cells_exact=daily_nums,case_numeric_cells_exact=case_nums,verified_financial_cross_sections=fin_checked,
             max_eps_error_yuan=float(maxdiff),verified_five_session_limit_cross_sections=trade_checked,
             all_price_rows_reconciled=bool(bundle),html_bytes=size,largest_chart_shard_bytes=max(x["bytes"] for x in inf.values()),
             shard_bytes=sum(x["bytes"] for x in inf.values()),shards=len(inf),matched_guidance_records=len(corp),forecast_source_check="000060.XSHE/2024-08-28/FY2024")
    (tab/"quality.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,ensure_ascii=True),flush=True)

