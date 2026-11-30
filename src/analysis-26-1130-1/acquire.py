"""Freeze missing dated memberships, early statements and a reproducible broker sample."""
from pathlib import Path
import argparse
import hashlib
import json
import time

import h5py
import pandas as pd
import rqdatac as rq
from inherit import INHERITED

HERE = Path(__file__).resolve().parent
END = "2026-08-20"
FIELDS = ["basic_earnings_per_share", "operating_revenue", "net_profit_parent_company",
          "cash_flow_from_operating_activities", "cash_paid_for_asset", "total_assets", "total_shares"]
REPORT_FIELDS = ["eps_t", "eps_t1", "net_profit_t", "net_profit_t1", "grade_coef"]


def retrieve(fn):
    for attempt in range(3):
        try:
            return fn()
        except (ConnectionError, TimeoutError, OSError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def save_frame(frame, path):
    tmp = path.with_suffix(".partial")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def acquire(mode, bundle, dest, cap):
    dest.mkdir(parents=True, exist_ok=True)
    rq.init()
    quota = rq.user.get_quota()
    ledger = dest / "quota.json"
    budget = json.loads(ledger.read_text()) if ledger.exists() else {"start": quota["bytes_used"]}
    def check():
        q = rq.user.get_quota()
        budget.update(latest=q["bytes_used"], limit=q["bytes_limit"])
        ledger.write_text(json.dumps(budget), encoding="utf-8")
        if q["bytes_used"] - budget["start"] > cap * 2 ** 20 or q["bytes_limit"] - q["bytes_used"] < 200 * 2 ** 20:
            raise RuntimeError("Acquisition byte guard reached; inspect completed partitions")
    folder = dest / mode
    folder.mkdir(exist_ok=True)
    if mode == "members":
        groups = pd.read_parquet(INHERITED / "price_coverage.parquet")
        for num, (code, part) in enumerate(groups.groupby("code")):
            path = folder / (code + ".parquet")
            if path.exists():
                continue
            if num % 8 == 0:
                check()
            beg, end = part.declared_start.min(), part.declared_end.max()
            data = retrieve(lambda: rq.index_components(code + ".INDX", start_date=beg, end_date=end, return_create_tm=True)) or {}
            changes, previous = [], None
            for day, (members, created) in sorted(data.items()):
                signature = (tuple(sorted(set(members))), pd.Timestamp(created))
                if signature != previous:
                    changes.append((pd.Timestamp(day), signature[1], list(signature[0])))
                    previous = signature
            save_frame(pd.DataFrame(changes, columns=["effective","created","members"]), path)
            if num % 50 == 0: print(mode, num, code, len(changes), flush=True)
    else:
        with h5py.File(bundle / "stocks.h5") as f:
            codes = sorted(s for s in f if s.endswith((".XSHG",".XSHE",".XBSE")))
        if mode == "early":
            with h5py.File(bundle / "stocks.h5") as f:
                codes = [s for s in codes if len(f[s]) and f[s][0]["datetime"] < 20140101000000]
        if mode == "forecasts":
            codes = [s for s in codes if int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") % 4 == 0]
        for number, start in enumerate(range(0, len(codes), 18 if mode == "forecasts" else 55)):
            ids = codes[start:start+(18 if mode == "forecasts" else 55)]
            path = folder / (ids[0] + ".parquet")
            if path.exists(): continue
            check()
            if mode == "early":
                frame = retrieve(lambda: rq.get_pit_financials_ex(ids, FIELDS.copy(), "2003q1", "2012q4", date=END, statements="all"))
            else:
                frame = retrieve(lambda: rq.consensus.get_indicator(ids, None, REPORT_FIELDS.copy(), start_date="2004-01-01", end_date=END, date_rule="rpt_dt"))
            save_frame(frame.reset_index() if frame is not None else pd.DataFrame(), path)
            if number % 10 == 0: print(mode, number, len(ids), len(frame) if frame is not None else 0, flush=True)
    check()
    (folder / "complete.json").write_text(json.dumps({"complete":True,"files":len(list(folder.glob("*.parquet"))),"cutoff":END}),encoding="utf-8")
    print(mode, "complete", budget, flush=True)


if __name__ == "__main__":
    root = argparse.ArgumentParser()
    root.add_argument("mode", choices=["members", "early", "forecasts"])
    root.add_argument("--bundle", type=Path, required=True)
    root.add_argument("--dest", type=Path, default=HERE / "private" / "rq")
    root.add_argument("--cap-mib", type=int, default=700)
    a = root.parse_args()
    acquire(a.mode, a.bundle, a.dest, a.cap_mib)

