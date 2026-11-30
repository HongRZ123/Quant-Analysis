"""Pack lazy, per-series chart data and public reading tables."""
from pathlib import Path
import base64
import gzip
import json
import hashlib
from html import escape
import numpy as np
import orjson
import pandas as pd
from cases import STAGES
from panel import KEY, HERE
from inherit import INHERITED

def columns(frame):
    result={}
    for k in frame.columns:
        col=frame[k]
        if pd.api.types.is_datetime64_any_dtype(col): result[k]=col.dt.strftime("%Y-%m-%d").where(col.notna(),None).tolist()
        elif pd.api.types.is_numeric_dtype(col): result[k]=np.ascontiguousarray(col.to_numpy())
        else:result[k]=col.where(col.notna(),None).tolist()
    return result

def groups(frame):
    return frame.groupby(KEY,sort=True)

def pack(private,out):
    tab=out/"tables";assets=out/"assets";assets.mkdir(exist_ok=True)
    series=pd.read_parquet(INHERITED/"price_coverage.parquet")
    c=pd.read_parquet(tab/"cases.parquet")
    curve=groups(pd.read_parquet(tab/"daily.parquet"))
    cases=groups(c)
    relation=groups(pd.read_parquet(INHERITED/"interval_relationships.parquet"))
    evidence=groups(pd.read_parquet(INHERITED/"detections.parquet"))
    facts=json.loads((HERE/"facts.json").read_text(encoding="utf-8"))
    pd.DataFrame(facts).to_csv(tab/"facts.csv",index=False)
    catalog=[];files={};matches=[]
    for number,row in enumerate(series.sort_values(KEY).itertuples(index=False)):
        key=(row.version,row.level,row.code);tag=f"s{number:03}"
        d=curve.get_group(key).reset_index(drop=True); g=cases.get_group(key).reset_index(drop=True)
        ids={cid:i for i,cid in enumerate(g.candidate_id)}
        m=pd.read_parquet(private/"rq"/"members"/(row.code+".parquet"))
        dates=d.date.dt.strftime("%Y-%m-%d")
        related=[]
        for f in facts:
            if not dates.iloc[0]<=f["published"]<=dates.iloc[-1]:continue
            # A non-trading release date uses the last roster effective by that calendar date.
            step=m.effective.searchsorted(pd.Timestamp(f["published"]),side="right")-1
            applies=f["theme"]==row.code or (step>=0 and f["stock"] in m.members.iloc[step])
            if not applies:continue
            related.append(f["id"])
            for rec in g.loc[(g.window_start<=f["published"])&(g.window_end>=f["published"])].itertuples():
                phase="形成前" if f["published"]<rec.start_date else "段后" if f["published"]>rec.end_date else "上涨段"
                matches.append((f["id"],rec.candidate_id,phase))
        rel=relation.get_group(key) if key in relation.groups else pd.DataFrame()
        edges=[[ids[a],ids[b],kind,int(inter),float(iou),bool(ep)] for a,b,kind,inter,iou,ep in
               rel[["candidate_a","candidate_b","relation","intersection_sessions","iou","same_episode"]].itertuples(index=False,name=None)] if len(rel) else []
        det=evidence.get_group(key)
        tr=det[["candidate_id","method","first_cross_date","confirmation_date","confirmation_status"]].copy()
        tr["candidate_id"]=tr.candidate_id.map(ids)
        payload={"days":columns(d.drop(columns=KEY)),"cases":columns(g.drop(columns=KEY+["name"])),
                 "relations":edges,"triggers":columns(tr),"facts":related}
        raw=orjson.dumps(payload,option=orjson.OPT_SERIALIZE_NUMPY)
        packed=base64.b64encode(gzip.compress(raw,compresslevel=5,mtime=0)).decode("ascii")
        path=assets/(tag+".js")
        path.write_text('window.receiveSeries("'+tag+'","'+packed+'");',encoding="ascii")
        files[path.name]={"bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                          "payload_sha256":hashlib.sha256(raw).hexdigest(),"cases":len(g),"days":len(d),"edges":len(edges),"triggers":len(tr)}
        catalog.append([tag,row.version,int(row.level),row.code,row.name,len(g)])
    pd.DataFrame(matches,columns=["fact_id","candidate_id","phase"]).to_csv(tab/"fact_links.csv",index=False)
    (tab/"input_versions.json").write_bytes((private/"input_hashes.json").read_bytes())
    (tab/"atlas_manifest.json").write_bytes(orjson.dumps(files,option=orjson.OPT_INDENT_2))
    items="".join('<li><a href="'+x[0]+'.js">'+escape(f"{x[1]} · L{x[2]} · {x[3]} {x[4]}")+'</a></li>' for x in catalog)
    (assets/"index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>逐指数数据目录</title><h1>逐指数数据目录</h1><p>每个文件含一个指数版本的完整数值和行情关系。交互阅读请返回图册。</p><ul>'+items+'</ul></html>',encoding="utf-8")
    return catalog,files

