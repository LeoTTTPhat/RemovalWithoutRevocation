#!/usr/bin/env python3
"""Scan a bundle for anything that would break double-blind review.

Run before uploading. Two kinds of pattern:

*Structural* patterns are built in and identify nobody in particular --- home
directory paths, e-mail addresses, git remotes, SSH keys. They fire on the shape
of a leak rather than on a name, so this file carries no identity and is safe to
ship inside the artifact it checks.

*Name* patterns come from the command line or ANON_NAMES, never from a file in
the repository, for the same reason. They are matched on word boundaries: a
substring search for a surname finds it inside unrelated repository names, which
is a false positive that trains you to ignore the tool. Our own scan turned up
exactly one such hit --- a model called `nelsonhawk/...` --- and nothing real.

    ./anon_scan.py ../dist/bundle --names "Ada Lovelace" --names lovelace

Exits non-zero on any hit, so it can gate a release.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

# Shapes of a leak, not identities. Keep these conservative: a noisy scanner
# gets switched off, and a switched-off scanner catches nothing.
STRUCTURAL: list[tuple[str, str]] = [
    ("home directory path", r"/(?:Users|home)/[A-Za-z0-9._-]+/"),
    ("e-mail address", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("git ssh remote", r"git@[A-Za-z0-9.-]+:[A-Za-z0-9._/-]+"),
    ("github/gitlab user URL", r"https?://(?:www\.)?(?:github|gitlab)\.com/[A-Za-z0-9._-]+"),
    ("private key block", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("orcid", r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b"),
]

# Line by line, because the census snapshot is 50 MB and slurping it is not.
SKIP_SUFFIX = {".pdf", ".png", ".jpg", ".jpeg", ".gz", ".zip", ".pyc", ".xdv"}
SKIP_DIR = {".git", "__pycache__", ".pytest_cache", "dist"}


def patterns(names: list[str]) -> list[tuple[str, re.Pattern]]:
    out = [(label, re.compile(rx)) for label, rx in STRUCTURAL]
    for n in names:
        # Word boundaries: a bare substring search finds a surname inside
        # unrelated repository names, and this file must carry no name itself.
        out.append((f"name {n!r}", re.compile(rf"\b{re.escape(n)}\b", re.I)))
    return out


# RFC 2606 reserves these for documentation, so an address in one is not a
# person's address and never can be. Excluding them here rather than
# allowlisting the two files that use them keeps the rule true in general --
# and keeps `package.sh`'s hard gate usable, which an expected-failure gate
# would not be.
RESERVED = re.compile(r"@(?:[A-Za-z0-9.-]+\.)?example\.(?:com|org|net)$|\.example$",
                      re.I)


def _benign(label: str, frag: str) -> bool:
    return label == "e-mail address" and bool(RESERVED.search(frag))


def scan_file(path: Path, pats: list[tuple[str, re.Pattern]]) -> list[str]:
    hits: list[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, 1):
                for label, rx in pats:
                    m = rx.search(line)
                    if m:
                        frag = m.group(0)[:80]
                        if _benign(label, frag):
                            continue
                        hits.append(f"{path}:{lineno}: {label}: {frag}")
    except OSError as e:
        hits.append(f"{path}: unreadable ({e})")
    return hits


def scan_git(root: Path, pats: list[tuple[str, re.Pattern]]) -> list[str]:
    """Check what the history would publish, not just the checkout.

    A tree that scans clean still de-anonymises you the moment it is pushed:
    every commit carries an author and committer identity, and `git remote`
    carries wherever it has been. Neither lives in a file, so the file walk
    below cannot see them.
    """
    import subprocess

    out: list[str] = []

    def run(*args: str) -> list[str]:
        try:
            r = subprocess.run(["git", "-C", str(root), *args],
                               capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as e:
            return [f"git {' '.join(args)}: {e}"]
        if r.returncode != 0:
            return []
        return [ln for ln in r.stdout.splitlines() if ln.strip()]

    for who in run("log", "--all", "--format=%an <%ae>%n%cn <%ce>"):
        for label, rx in pats:
            m = rx.search(who)
            if m and not _benign(label, m.group(0)):
                out.append(f"git history: {label}: {who}")
                break
    for remote in run("remote", "-v"):
        for label, rx in pats:
            m = rx.search(remote)
            if m and not _benign(label, m.group(0)):
                out.append(f"git remote: {label}: {remote}")
                break
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="directory to scan")
    ap.add_argument("--names", action="append", default=[],
                    help="literal name to flag; repeatable. Also read from "
                         "ANON_NAMES (comma-separated).")
    ap.add_argument("--quiet", action="store_true",
                    help="print only the verdict")
    ap.add_argument("--git", action="store_true",
                    help="also check git history: author and committer name, "
                         "e-mail and remote URLs. The working tree can be "
                         "spotless while every commit carries your address.")
    args = ap.parse_args()

    names = list(args.names)
    names += [n.strip() for n in os.environ.get("ANON_NAMES", "").split(",")
              if n.strip()]
    if not names:
        print("note: no --names given; scanning for structural leaks only.\n"
              "      Pass your own names and institution to catch the rest.",
              file=sys.stderr)

    pats = patterns(names)
    if not args.root.exists():
        sys.exit(f"{args.root}: no such directory")

    hits, scanned = [], 0
    if args.git:
        hits += scan_git(args.root, pats)
    root = args.root.resolve()
    for path in sorted(args.root.rglob("*")):
        if not path.is_file():
            continue
        # Relative to the root, not absolute: the bundle is staged under
        # dist/, and matching absolute components skipped every file in it.
        rel = path.resolve().relative_to(root)
        if any(part in SKIP_DIR for part in rel.parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIX:
            continue
        scanned += 1
        hits += scan_file(path, pats)

    if not args.quiet:
        for h in hits:
            print(h)
    print(f"\nscanned {scanned} files under {args.root}: "
          f"{len(hits)} potential identifier(s)")
    if scanned == 0:
        print("ERROR: nothing was scanned. A gate that examines no files "
              "passes everything; treat this as a failure.", file=sys.stderr)
        return 2
    if hits:
        print("REVIEW EACH HIT. A repository name can legitimately contain a "
              "name-like substring; a home directory path never can.")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
