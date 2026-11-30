"""Check every published attachment against bytes produced by the website collector."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_url")
    parser.add_argument("staged_folder", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if urlsplit(args.report_url).scheme != "https" or not args.report_url.endswith("/Report.html"):
        parser.error("Expected an HTTPS article attachment ending in /Report.html")
    paths = sorted(p for p in args.staged_folder.rglob("*") if p.is_file())
    manifest = json.loads((args.staged_folder / "tables/atlas_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == {p.name for p in paths if p.parent.name == "assets" and p.suffix == ".js"}

    def verify(file):
        relative = file.relative_to(args.staged_folder).as_posix()
        url = urljoin(args.report_url, quote(relative, safe="/"))
        with file.open("rb") as local:
            expected = hashlib.file_digest(local, "sha256").hexdigest()
        for attempt in range(3):
            try:
                req = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "HongRZ-Report-Verify/1"})
                with urlopen(req, timeout=35) as response:
                    assert response.status == 200 and response.geturl() == url, relative
                    content = response.read()
                assert hashlib.sha256(content).hexdigest() == expected, relative
                return len(content)
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    with ThreadPoolExecutor(max_workers=4) as pool:
        sizes = list(pool.map(verify, paths))
    report = dict(report_url=args.report_url, verified_files=len(paths), verified_charts=len(manifest),
                  verified_bytes=sum(sizes), digest="SHA-256", all_files_identical=True)
    args.receipt.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
