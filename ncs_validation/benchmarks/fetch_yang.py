"""Fetch CC-BY-4.0 Yang et al. (2022), Zenodo 6969773, verify the publisher's checksums."""
import csv
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "yang_2022"
URL = "https://zenodo.org/api/records/6969773"


def fetch(url):
    for retry in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as stream:
                return stream.read()
        except OSError:
            if retry == 2:
                raise
            time.sleep(3)


def main():
    record = json.loads(fetch(URL))
    assert record["metadata"]["license"]["id"] == "cc-by-4.0"
    DATA.mkdir(exist_ok=True)
    rows = []
    for f in sorted(record["files"], key=lambda r: r["key"]):
        file = f["key"]
        if not re.fullmatch(r"[0-9.sm-]+\.xlsx", file):
            raise ValueError(file)
        path = DATA / file
        blob = path.read_bytes() if path.exists() else fetch(URL + "/files/" + file + "/content")
        if "md5:" + hashlib.md5(blob).hexdigest() != f["checksum"]:
            raise ValueError("MD5 mismatch: " + file)
        if not path.exists():
            path.write_bytes(blob)
        print(file, len(blob), flush=True)
        rows.append((file, len(blob), f["checksum"], hashlib.sha256(blob).hexdigest()))
    with (ROOT / "yang_files.csv").open("w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(("filename", "bytes", "zenodo_md5", "sha256"))
        w.writerows(rows)


if __name__ == "__main__":
    main()
