"""Extract the 100 Hz part of the PTB-XL zip, verifying checksums. Standard library only.

Usage: python scripts/extract.py
"""

import argparse
import hashlib
import zipfile
from pathlib import Path, PurePosixPath

METADATA_FILES = {"ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt", "SHA256SUMS.txt"}


def extract_verified(zip_path: Path, out: Path) -> None:
    """Extract metadata and records100/, checking every file against SHA256SUMS.txt."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        sums_name = next(n for n in names if PurePosixPath(n).name == "SHA256SUMS.txt")
        prefix = sums_name.removesuffix("SHA256SUMS.txt")
        expected = {}
        for line in zf.read(sums_name).decode().splitlines():
            digest, _, rel = line.strip().partition(" ")
            expected[rel.strip()] = digest

        wanted = [
            rel
            for rel in (n.removeprefix(prefix) for n in names)
            if rel in METADATA_FILES or rel.startswith("records100/")
        ]
        unlisted = []
        for rel in wanted:
            target = (out / rel).resolve()
            if not target.is_relative_to(out.resolve()):
                raise ValueError(f"unsafe path in zip: {rel}")
            payload = zf.read(prefix + rel)
            if rel not in expected:
                unlisted.append(rel)
            elif hashlib.sha256(payload).hexdigest() != expected[rel]:
                raise ValueError(f"checksum mismatch: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    print(f"extracted {len(wanted)} files, {len(wanted) - len(unlisted)} checksums verified")
    print(f"not listed in SHA256SUMS.txt: {unlisted[:5]} ({len(unlisted)} total)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("data/raw/ptb-xl-1.0.3.zip"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/ptbxl"))
    args = parser.parse_args()
    extract_verified(args.zip, args.raw)
    (args.raw / ".verified").touch()


if __name__ == "__main__":
    main()
