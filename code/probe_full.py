"""The full declared-parent probe, built to survive six hours unattended.

Differences from removals.py, all of them about not losing a long run:

  checkpointing   partial results are flushed every FLUSH results, so a crash
                  costs at most that many requests rather than the whole run
  resume          restarting skips identifiers already in the checkpoint
  adaptive rate   a 429 permanently slows the prober rather than only sleeping
                  once; the platform's answer to "too fast" is taken as a
                  standing instruction, not a one-off
  bounded abort   the run still gives up entirely if throttling persists after
                  the slowdown, because a study that has to be told three times
                  is not being courteous

Read-only, unauthenticated, public endpoints. No weights are fetched.
"""

from __future__ import annotations

import argparse
import json
import platform
import signal
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

from removals import parent_index

API = "https://huggingface.co/api/models/"
UA = "usenix-sec27-retraction-study (academic measurement; read-only metadata)"
RESULTS = Path(__file__).parent.parent / "eval" / "results"
FLUSH = 250


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


class Prober:
    def __init__(self, rate: float, abort_after: int = 25):
        self.interval = 1.0 / rate
        self.base_interval = self.interval
        self.abort_after = abort_after
        self.throttles = 0
        self._last = 0.0
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA

    def _pace(self) -> None:
        now = time.monotonic()
        wait = self._last + self.interval - now
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def status(self, model_id: str) -> dict:
        for attempt in range(3):
            self._pace()
            try:
                r = self.s.get(API + model_id, timeout=30)
            except Exception as e:
                if attempt == 2:
                    return {"id": model_id, "state": "error",
                            "err": type(e).__name__}
                time.sleep(5 * (attempt + 1))
                continue

            if r.status_code == 200:
                j = r.json()
                return {"id": model_id, "state": "present", "sha": j.get("sha"),
                        "gated": j.get("gated"), "private": j.get("private"),
                        "downloads": j.get("downloads"),
                        "lastModified": j.get("lastModified")}
            if r.status_code in (401, 403):
                return {"id": model_id, "state": "restricted",
                        "code": r.status_code}
            if r.status_code == 404:
                return {"id": model_id, "state": "absent"}
            if r.status_code == 429:
                self.throttles += 1
                # Treat "too fast" as standing instruction: slow down for good.
                self.interval = min(self.interval * 1.5, 5.0)
                back = min(30.0 * (attempt + 1), 120.0)
                print(f"  429 (#{self.throttles}); interval now "
                      f"{self.interval:.2f}s; sleeping {back:.0f}s",
                      flush=True)
                time.sleep(back)
                if self.throttles >= self.abort_after:
                    raise RuntimeError(
                        f"aborting after {self.throttles} rate-limit responses")
                continue
            return {"id": model_id, "state": "other", "code": r.status_code}
        return {"id": model_id, "state": "throttled", "code": 429}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    ap.add_argument("--rate", type=float, default=1.5)
    ap.add_argument("--out", type=Path, default=RESULTS / "removals_full.json")
    ap.add_argument("--ckpt", type=Path,
                    default=RESULTS / "removals_full.partial.jsonl")
    a = ap.parse_args()

    idx, parents = parent_index(a.census)
    children, present = idx["children"], idx["present"]
    todo = sorted(p for p in parents if p not in present)

    done: dict = {}
    if a.ckpt.exists():
        for line in a.ckpt.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    done[r["id"]] = r
                except Exception:
                    pass
        print(f"resuming: {len(done):,} already probed", flush=True)

    remaining = [p for p in todo if p not in done]
    print(f"distinct declared parents: {len(parents):,}", flush=True)
    print(f"  observed present in census: {len(parents)-len(todo):,}", flush=True)
    print(f"  to probe: {len(todo):,}  (remaining {len(remaining):,})",
          flush=True)
    print(f"  eta {len(remaining)/a.rate/3600:.1f} h at {a.rate}/s", flush=True)

    probe = Prober(a.rate)
    buf: list = []
    t0 = time.time()
    aborted = None

    def flush() -> None:
        if buf:
            with a.ckpt.open("a") as f:
                for r in buf:
                    f.write(json.dumps(r) + "\n")
            buf.clear()

    def on_signal(sig, frame):
        flush()
        print("  signal received; checkpoint flushed", flush=True)
        sys.exit(1)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    try:
        for i, m in enumerate(remaining):
            r = probe.status(m)
            done[m] = r
            buf.append(r)
            if len(buf) >= FLUSH:
                flush()
                el = time.time() - t0
                rate = (i + 1) / el if el else 0
                left = (len(remaining) - i - 1) / rate / 3600 if rate else 0
                print(f"  {i+1:,}/{len(remaining):,}  "
                      f"{rate:.2f}/s  eta {left:.1f} h", flush=True)
    except RuntimeError as e:
        aborted = str(e)
        print(f"  STOPPING: {e}", flush=True)
    finally:
        flush()

    results = [done[p] for p in todo if p in done]
    by_state = defaultdict(int)
    for r in results:
        by_state[r["state"]] += 1

    vanished = [r for r in results if r["state"] in ("absent", "restricted")]
    orphan = {r["id"]: children.get(r["id"], []) for r in vanished}

    out = {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "census": a.census.name,
            "rate_per_s": a.rate,
            "final_interval_s": probe.interval,
            "throttles": probe.throttles,
            "aborted": aborted,
            "elapsed_s": time.time() - t0,
            "method": ("declared-parent probing: a parent named by a surviving "
                       "child that no longer resolves is a retrospective "
                       "disappearance with its derivative set attached"),
            "caveats": [
                "the API answers 401 for a repository that never existed, so "
                "401 means 'not publicly resolvable' and does not distinguish "
                "deleted from renamed from private",
                "a gated model answers 200, so gating is excluded",
                "derivative counts are lower bounds: only children inside the "
                "census are counted",
            ],
        },
        "totals": {
            "distinct_parents": len(parents),
            "observed_present_in_census": len(parents) - len(todo),
            "probed": len(results),
            "by_state": dict(by_state),
            "vanished_parents": len(vanished),
            # Edges, not artifacts: a merge declaring two unresolvable parents
            # contributes two. The distinct count is what the paper quotes as
            # direct derivatives, and the gap is exactly the multi-parent merges.
            "orphaned_edges": sum(len(v) for v in orphan.values()),
            "orphaned_derivatives_distinct": len(
                {c for v in orphan.values() for c in v}),
        },
        "results": results,
        "orphan_children": orphan,
    }
    a.out.write_text(json.dumps(out))
    print(json.dumps(out["totals"], indent=1), flush=True)


if __name__ == "__main__":
    main()
