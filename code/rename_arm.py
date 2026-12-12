"""Does the platform publish a signal when a repository moves rather than dies?

This arm exists because of a defect we found in our own instrument. The census
probe classified any HTTP 200 as `present` and never compared the identifier the
API returned against the one it asked for. The API follows a repository move
silently: requesting a transferred repo returns 200 with the *new* owner in the
`id` field, and requesting a case-mismatched name returns 200 with the canonical
casing. So a rename that the platform tracks is not silent after all --- it is
observable as a 200 whose `id` differs from the request --- and the claim that
no public signal separates renamed from deleted was too strong as written.

Two consequences, pulling in opposite directions, and we measure rather than
argue about which dominates:

  1. It narrows a claim. Renames performed through the platform's own move
     operation ARE distinguishable. What stays indistinguishable is deletion,
     privatisation, never-existed, and a re-upload elsewhere that leaves no
     redirect behind.
  2. It strengthens the ceiling. Because a tracked rename answers 200, the
     401 population excludes it, so "it was probably just renamed" is a weaker
     alternative explanation for the unresolvable set than we had conceded.

The measurement is a random sample of parents the full probe recorded as
present, re-fetched with the returned identifier compared against the requested
one. Sampling rather than re-probing all of them is a courtesy constraint, and
the sample is random rather than download-ordered so the rate is not read off
the head of the distribution.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

RESULTS = Path(__file__).parent.parent / "eval" / "results"
UA = "retraction-closure-research/1.0 (measurement study; contact in paper)"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def wilson(k: int, n: int) -> list[float]:
    if not n:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, (c - m) / d), min(1.0, (c + m) / d)]


class Hub:
    def __init__(self, delay: float = 0.8):
        self.delay, self.requests, self.errors, self._last = delay, 0, 0, 0.0

    def get(self, url: str):
        gap = self.delay - (time.time() - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.time()
        self.requests += 1
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            r = urllib.request.urlopen(req, timeout=30)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, None
        except Exception:
            self.errors += 1
            return None, None

    def model(self, mid: str):
        return self.get("https://huggingface.co/api/models/"
                        + urllib.parse.quote(mid, safe="/"))


def classify(requested: str, returned: str) -> str:
    """How the identifier the API answered with differs from the one we asked."""
    if returned == requested:
        return "same"
    if returned.lower() == requested.lower():
        return "case_only"
    r_owner, _, r_name = requested.partition("/")
    n_owner, _, n_name = returned.partition("/")
    if r_owner.lower() != n_owner.lower() and r_name.lower() == n_name.lower():
        return "owner_transfer"
    if r_owner.lower() == n_owner.lower():
        return "name_change"
    return "both_changed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--removals", type=Path,
                    default=RESULTS / "removals_full.json")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--delay", type=float, default=0.8)
    ap.add_argument("--out", type=Path, default=RESULTS / "renames.json")
    a = ap.parse_args()

    rem = json.loads(a.removals.read_text())
    present = sorted(r["id"] for r in rem["results"] if r["state"] == "present")
    rng = random.Random(a.seed)
    sample = rng.sample(present, min(a.n, len(present)))

    hub = Hub(a.delay)
    tally: dict[str, int] = defaultdict(int)
    moved: list[dict] = []
    for i, mid in enumerate(sample, 1):
        code, body = hub.model(mid)
        if code != 200 or not isinstance(body, dict):
            tally[f"no_longer_200_{code}"] += 1
            continue
        got = body.get("id") or mid
        k = classify(mid, got)
        tally[k] += 1
        if k != "same":
            moved.append({"requested": mid, "returned": got, "kind": k})
        if i % 50 == 0:
            print(f"  {i}/{len(sample)}  {dict(tally)}", flush=True)

    n_ok = sum(v for k, v in tally.items() if not k.startswith("no_longer"))
    n_moved = n_ok - tally["same"]
    out = {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "requests_issued": hub.requests, "transport_errors": hub.errors,
            "seed": a.seed, "delay_s": a.delay,
            "description": ("random sample of parents the full probe recorded "
                            "as present, re-fetched with the returned id "
                            "compared against the requested id"),
        },
        "population": {
            "present_parents": len(present),
            "sampled": len(sample),
            "answered_200": n_ok,
        },
        "tally": dict(tally),
        "redirect_rate": n_moved / n_ok if n_ok else 0.0,
        "redirect_ci95": wilson(n_moved, n_ok),
        "finding": ("a repository move answers 200 with a different id, so a "
                    "tracked rename IS publicly distinguishable from a "
                    "deletion; what stays indistinguishable is deleted vs "
                    "private vs never-existed vs re-uploaded elsewhere"),
        "examples": moved[:25],
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f"\nsampled {len(sample)} present parents, {n_ok} answered 200")
    print(f"redirected: {n_moved} ({out['redirect_rate']*100:.1f}%), "
          f"95% CI [{out['redirect_ci95'][0]*100:.1f}, "
          f"{out['redirect_ci95'][1]*100:.1f}]")
    for k, v in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"  {k:22s} {v}")


if __name__ == "__main__":
    main()
