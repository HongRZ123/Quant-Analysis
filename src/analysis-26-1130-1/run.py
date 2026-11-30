"""Reproduce the full empirical experiment from versioned local inputs."""
import argparse
from pathlib import Path
import os
import json
import pandas as pd
from panel import HERE, prices, daily_panel
from observations import prepare
from cases import compare_cases

OUT=HERE.parents[1]/"output"/HERE.name

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["inputs","daily","cases","events","summary","report","verify","all"])
    parser.add_argument("--bundle",type=Path,default=os.environ.get("SOROS_BUNDLE"))
    parser.add_argument("--data-root",type=Path,default=os.environ.get("SOROS_DATA_ROOT"))
    parser.add_argument("--private",type=Path,default=HERE/"private")
    a=parser.parse_args()
    pr=a.private;pr.mkdir(parents=True,exist_ok=True)
    steps=["inputs","daily","cases","events","summary","report","verify"] if a.stage=="all" else [a.stage]
    OUT.mkdir(exist_ok=True,parents=True)
    evidence=OUT/"tables";evidence.mkdir(exist_ok=True)
    if any(s in steps for s in ["inputs","daily"]):
        if not a.bundle: parser.error("--bundle is required for inputs/daily")
        panel,calendar=prices(a.bundle)
    if "inputs" in steps:
        if not a.data_root: parser.error("--data-root is required for inputs")
        print(prepare(a.bundle,a.data_root,pr,calendar),flush=True)
    if "daily" in steps: daily_panel(panel,calendar,pr)
    if "cases" in steps:
        compare_cases(pd.read_parquet(pr/"panel.parquet"),pr).to_parquet(evidence/"cases.parquet",index=False)
    if "events" in steps:
        if not a.bundle: parser.error("--bundle is required for events")
        from event_study import enrich
        enrich(pr,evidence,a.bundle)
    if "summary" in steps:
        from statistics_tables import summarize
        summarize(pr,OUT)
    if "report" in steps:
        from report import render
        render(pr,OUT)
    if "verify" in steps:
        from verify import check
        check(pr,OUT,a.bundle)

if __name__=="__main__": main()

