"""Download only Georgia and Chapman-Shaoxing from Challenge 2021 (about 2.5 GB), and verify them.

Safe to rerun: files that already match their published SHA-256 are skipped.
Usage: python scripts/download_external.py
"""

import hashlib
import http.client
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HOST = "physionet.org"
BASE = "/files/challenge-2021/1.0.3/"
OUT = Path("data/raw/challenge2021")
WANTED = re.compile(
    r"^([0-9a-f]{64})\s+\*?(training/(?:georgia|chapman_shaoxing)/g\d+/\w+\.(?:hea|mat))$"
)
EXPECTED_FILES = 41182
_local = threading.local()


def fetch(path: str) -> bytes:
    """One kept-open connection per thread: a new one for every small file is far slower."""
    for attempt in range(6):
        try:
            if getattr(_local, "conn", None) is None:
                _local.conn = http.client.HTTPSConnection(HOST, timeout=60)
            _local.conn.request("GET", BASE + path, headers={"User-Agent": "python-http"})
            response = _local.conn.getresponse()
            data = response.read()
            if response.status == 200:
                return data
            error: Exception = OSError(f"HTTP {response.status} for {path}")
        except (OSError, http.client.HTTPException) as caught:
            error = caught
        if getattr(_local, "conn", None) is not None:
            _local.conn.close()
        _local.conn = None
        if attempt < 5:
            time.sleep(2**attempt)
    raise error


def get(digest: str, path: str) -> None:
    target = OUT / path
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        return
    data = fetch(path)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"checksum mismatch: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    partial.write_bytes(data)
    partial.replace(target)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sums = OUT / "SHA256SUMS.txt"
    if not sums.exists():
        sums.write_bytes(fetch("SHA256SUMS.txt"))
    wanted = [m.groups() for line in sums.read_text().splitlines() if (m := WANTED.match(line))]
    if len(wanted) != EXPECTED_FILES:
        sys.exit(f"expected {EXPECTED_FILES} files in the checksum list, found {len(wanted)}")
    failed = []
    start = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        jobs = {pool.submit(get, *item): item[1] for item in wanted}
        for i, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failed.append(f"{jobs[job]}: {job.exception()}")
            if i % 1000 == 0:
                print(i, "files", round(time.perf_counter() - start), "s", flush=True)
    print(f"{len(wanted) - len(failed)} of {len(wanted)} files verified")
    if failed:
        sys.exit("\n".join(failed[:10]))


if __name__ == "__main__":
    main()
