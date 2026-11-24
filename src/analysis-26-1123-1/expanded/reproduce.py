from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("--bundle",type=Path,default=Path.home()/".rqalpha-plus/bundle/indexes.h5")
p.add_argument("--old",type=Path,default=(Path.home() / ".rqalpha" / "bundle" / "indexes.h5"))
p.add_argument("--industry",type=Path,default=(Path(__file__).resolve().parents[3] / "data" / "citics_2019"))
p.add_argument("--without-stock-proxy",action="store_true")
args=p.parse_args()
jobs=[
    ("history_scan.py","--bundle",args.bundle,"--old",args.old),
    ("layer_scan.py","--bundle",args.bundle),
    ("third_level.py","--bundle",args.bundle),
    ("long_handoff.py","--bundle",args.bundle),
]
if not args.without_stock_proxy:
    jobs.append(("pit_industry.py","--bundle-dir",args.bundle.parent,"--industry",args.industry))
jobs.append(("overview.py","--bundle",args.bundle,"--old",args.old))
for command in jobs:
    print("Running",command[0],flush=True)
    subprocess.run([sys.executable,*(str(x) for x in command)],cwd=root,check=True)

