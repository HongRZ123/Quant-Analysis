from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Rebuild the aggregate evidence and offline atlas.")
    parser.add_argument("--bundle", type=Path, required=True, help="Local RQAlpha Plus indexes.h5")
    parser.add_argument("--old-bundle", type=Path, default=(Path.home() / ".rqalpha" / "bundle" / "indexes.h5"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = args.bundle.expanduser().resolve(strict=True)
    panel = root / "panel.csv"
    evidence = root / "evidence"
    (root / "figures").mkdir(exist_ok=True)
    evidence.mkdir(exist_ok=True)
    jobs = (
        ("prepare_panel.py", "--bundle", str(source)),
        ("structure.py", "--panel", str(panel), "--out", str(evidence)),
        ("pair_checks.py",),
        ("temporal.py", "--panel", str(panel), "--out", str(evidence)),
        ("amount_scan.py", "--panel", str(panel), "--out", str(evidence), "--figure"),
        ("case_checks.py", "--bundle", str(source)),
        ("validate_cases.py", "--bundle", str(source), "--old-bundle", str(args.old_bundle)),
        ("group_transition.py", "--panel", str(panel)),
    )
    minute_data = root / "minute_server_aggregate.json"
    if minute_data.is_file():
        jobs += (("minute_finalize.py", "--aggregate", str(minute_data)),)
    jobs += (("build_atlas.py",),)
    for name, *options in jobs:
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, str(root / name), *options], cwd=root, check=True)


if __name__ == "__main__":
    main()

