"""Freeze only the inherited research objects required to reproduce this experiment."""
from pathlib import Path
import hashlib
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"analysis-26-1124-1"/"results"
INHERITED=HERE/"inherited"
CANDIDATE=["candidate_id","version","level","code","name","episode_id","parent_candidate_id","frequency_group","path_label",
    "start_date","end_date","duration","methods","family_count","confirmed_method_count","count_representative","nested",
    "total_return","relative_return","left_boundary"]
INTERNAL=["candidate_id","child_count","child_up_share","coverage_status","up_share","top5_positive_contribution_share",
          "daily_leader_change_share"]

def freeze():
    INHERITED.mkdir(exist_ok=True)
    evidence={}
    for name,cols in [("price_coverage",None),("candidates",CANDIDATE),("internal_summary",INTERNAL),
                      ("interval_relationships",None),("detections",None)]:
        path=PREVIOUS/(name+".csv")
        frame=pd.read_csv(path,usecols=cols,dtype={"code":str,"parent_code":str},low_memory=False)
        out=INHERITED/(name+".parquet")
        frame.to_parquet(out,index=False)
        evidence[name]={"source":"analysis-26-1124-1/results/"+path.name,"rows":len(frame),
          "source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"snapshot_sha256":hashlib.sha256(out.read_bytes()).hexdigest()}
    (INHERITED/"manifest.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")

if __name__=="__main__": freeze()

