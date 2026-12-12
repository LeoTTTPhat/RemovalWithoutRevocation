#!/usr/bin/env python3
"""Check regenerated tables against the tables printed in the paper.

The paper's LaTeX sources are not part of this repository, so a re-run cannot
be checked with `git diff`. Instead artifact/tables.sha256 records the SHA-256
of every generated table exactly as it went into the published PDF, and this
script compares a fresh run against those digests.

Three numbers are wall-clock timings and vary by a few percent per run:
\\revokeIngestMs, \\revokeClientMs and \\revokeIngestFullMs. On any line that
names one of them the digits are masked before hashing, so a table differs
only if something other than a timing changed.

Usage:
    check_tables.py DIR                 check every table listed in tables.sha256
    check_tables.py DIR --only A B      check only the named tables
    check_tables.py DIR --write A B     record the named tables as the reference
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path

DIGESTS = Path(__file__).resolve().parent.parent / "tables.sha256"
TIMING = re.compile(r"\\revoke(?:Ingest|Client|IngestFull)Ms\b")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def digest(path):
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    norm = "".join(NUMBER.sub("#", ln) if TIMING.search(ln) else ln
                   for ln in lines)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def reference():
    ref = {}
    for line in DIGESTS.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            value, name = line.split()
            ref[name] = value
    return ref


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", type=Path, help="folder holding the regenerated tables")
    ap.add_argument("--only", nargs="+", metavar="NAME")
    ap.add_argument("--write", nargs="+", metavar="NAME")
    a = ap.parse_args()

    if a.write:
        body = "".join(f"{digest(a.dir / n)}  {n}\n" for n in sorted(a.write))
        DIGESTS.write_text(
            "# SHA-256 of each generated table as printed in the paper.\n"
            "# Digits on lines naming a \\revoke...Ms timing are masked first;\n"
            "# see scripts/check_tables.py.\n" + body, encoding="utf-8")
        print(f"recorded {len(a.write)} digests in {DIGESTS.name}")
        return 0

    ref = reference()
    names = a.only or sorted(ref)
    bad = 0
    for name in names:
        path = a.dir / name
        if name not in ref:
            print(f"  no reference  {name}")
            bad += 1
        elif not path.exists():
            print(f"  missing       {name}")
            bad += 1
        elif digest(path) != ref[name]:
            print(f"  DIFFERS       {name}")
            bad += 1
        else:
            print(f"  matches       {name}")
    if bad:
        print(f"{bad} of {len(names)} tables do not match the paper", file=sys.stderr)
        return 1
    print(f"All {len(names)} tables match the paper.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
