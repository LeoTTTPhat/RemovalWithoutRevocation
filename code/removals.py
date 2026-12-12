"""Retrospective removal measurement.

The longitudinal problem is that removal events cannot be backfilled: a crawl
started today sees no removal that happened yesterday. This module supplies the
instrument that recovers them anyway.

Surviving models name their parents. A declared parent is an assertion, made by
a third party at upload time, that a repository *existed*. Probing those names
today therefore recovers removal events retrospectively: a parent that no longer
resolves is a repository that was present when the child was uploaded and is
absent now. Every such parent comes with its derivative set already attached --
the children that declared it -- which is exactly the closure whose fate the
paper is about.

For each vanished parent we then ask the question the paper could not previously
ask: are its derivatives still being served?

Read-only, unauthenticated, public endpoints. No weights are fetched.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://huggingface.co/api/models/"
UA = "usenix-sec27-retraction-study (academic measurement; read-only metadata)"
RESULTS = Path(__file__).parent.parent / "eval" / "results"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


class RateLimited(RuntimeError):
    """The platform asked us to stop. We stop."""


class Probe:
    """Single-threaded prober with a global rate ceiling and a hard abort.

    An earlier version of this probe ran at 10 requests per second across six
    workers and was rate-limited into uselessness: the majority of responses
    were HTTP 429, which destroys precisely the present-versus-absent
    distinction the instrument exists to draw. This version is single-threaded,
    an order of magnitude slower, backs off on the first 429, and aborts the
    whole run if throttling persists rather than pressing on. A study that has
    to be told twice is not being courteous.
    """

    def __init__(self, rate_per_s: float = 1.5, workers: int = 1,
                 abort_after_429: int = 5):
        self.min_interval = 1.0 / rate_per_s
        self.workers = 1
        self.abort_after_429 = abort_after_429
        self._429s = 0
        self._last = 0.0
        self._lock = threading.Lock()
        self._local = threading.local()

    def _sess(self) -> requests.Session:
        s = getattr(self._local, "s", None)
        if s is None:
            s = requests.Session()
            s.headers["User-Agent"] = UA
            self._local.s = s
        return s

    def _pace(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._last + self.min_interval - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._last = now

    def status(self, model_id: str) -> dict:
        """One model's disposition, from the documented detail endpoint."""
        self._pace()
        try:
            r = self._sess().get(API + model_id, timeout=30)
        except Exception as e:
            return {"id": model_id, "state": "error", "err": type(e).__name__}
        if r.status_code == 200:
            j = r.json()
            return {"id": model_id, "state": "present",
                    "sha": j.get("sha"), "gated": j.get("gated"),
                    "private": j.get("private"),
                    "downloads": j.get("downloads"),
                    "lastModified": j.get("lastModified")}
        if r.status_code in (401, 403):
            # Delisted-but-existing: restricted rather than removed. The paper's
            # 'privatisation' class -- withdrawn from discovery and nobody else.
            return {"id": model_id, "state": "restricted", "code": r.status_code}
        if r.status_code == 404:
            return {"id": model_id, "state": "absent"}
        if r.status_code == 429:
            # Back off immediately, and give up entirely if it keeps happening.
            self._429s += 1
            if self._429s >= self.abort_after_429:
                raise RateLimited(
                    f"aborting after {self._429s} rate-limit responses")
            time.sleep(30.0 * self._429s)
            return {"id": model_id, "state": "throttled", "code": 429}
        return {"id": model_id, "state": "other", "code": r.status_code}

    def map(self, ids, fn=None):
        fn = fn or self.status
        out = []
        for i, m in enumerate(ids):
            try:
                out.append(fn(m))
            except RateLimited as e:
                print(f"  STOPPING: {e}", flush=True)
                break
            if (i + 1) % 200 == 0:
                print(f"  probed {i+1:,}/{len(ids):,}", flush=True)
        return out


def parent_index(census_path: Path) -> tuple[dict, set]:
    """child -> parents, and the set of all distinct declared parent names."""
    d = json.loads(census_path.read_text())
    rows = d["rows"]
    present = {r["model_id"] for r in rows}
    children = defaultdict(list)
    parents = set()
    for r in rows:
        for p in r["declared_parents"]:
            p = str(p).strip()
            if not p or p.lower() in ("none", "null"):
                continue
            # Declarations are free text; keep only well-formed owner/name.
            if p.count("/") != 1:
                continue
            children[p].append(r["model_id"])
            parents.add(p)
    return {"children": dict(children), "present": present}, parents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap distinct parents probed (0 = all)")
    ap.add_argument("--rate", type=float, default=1.5)
    ap.add_argument("--out", type=Path, default=RESULTS / "removals.json")
    a = ap.parse_args()

    idx, parents = parent_index(a.census)
    children, present = idx["children"], idx["present"]

    # Parents already inside the census are present by construction; the
    # interesting set is the ones we have not already observed.
    unknown = sorted(p for p in parents if p not in present)
    if a.limit:
        # Probe the parents with the most declared derivatives first: those are
        # the removals whose closure is largest.
        unknown.sort(key=lambda p: -len(children[p]))
        unknown = unknown[:a.limit]

    print(f"distinct declared parents: {len(parents):,}")
    print(f"  already observed present in census: {len(parents) - len(unknown):,}")
    print(f"  to probe: {len(unknown):,}")

    probe = Probe(rate_per_s=a.rate)
    t0 = time.time()
    results = probe.map(unknown)
    el = time.time() - t0

    by_state = defaultdict(int)
    for r in results:
        by_state[r["state"]] += 1

    # The headline: derivatives of a parent that no longer resolves.
    vanished = [r for r in results if r["state"] in ("absent", "restricted")]
    orphan_children = {}
    for r in vanished:
        orphan_children[r["id"]] = children.get(r["id"], [])
    n_orphan_edges = sum(len(v) for v in orphan_children.values())
    n_orphans = len({c for v in orphan_children.values() for c in v})

    out = {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "census": str(a.census.name),
            "rate_per_s": a.rate, "elapsed_s": el,
            "method": ("declared-parent probing: a parent named by a surviving "
                       "child that no longer resolves is a retrospective "
                       "removal event with its derivative set attached"),
            "caveats": [
                "absent conflates deletion, rename and hard-privatisation",
                "restricted (401/403) is gated-or-private, not removed",
                "a malformed or hallucinated parent name is indistinguishable "
                "from a removed one at this resolution; see validation below",
                "derivative counts are lower bounds: only children inside the "
                "census are counted",
            ],
        },
        "totals": {
            "distinct_parents": len(parents),
            "probed": len(unknown),
            "by_state": dict(by_state),
            "vanished_parents": len(vanished),
            # Distinct artifacts, and the edge count they sit on. A merge
            # declaring two unresolvable parents contributes one artifact and
            # two edges; the paper quotes the artifact count.
            "orphaned_derivatives_distinct": n_orphans,
            "orphaned_edges": n_orphan_edges,
        },
        "results": results,
        "orphan_children": orphan_children,
    }
    a.out.write_text(json.dumps(out))
    print(json.dumps(out["totals"], indent=1))


if __name__ == "__main__":
    main()
