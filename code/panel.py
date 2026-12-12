"""The longitudinal panel: the measurement that cannot be backfilled.

A crawl started today sees no takedown from last year, which is why this paper
could only ever recover disappearances retrospectively. The complement is a
panel: a fixed cohort of artifacts, probed on a schedule, so that transitions
are observed as they happen rather than inferred afterwards.

Three strata, chosen so that each answers a different question:

  unresolvable   parents that already answer 401. Do they stay gone? Do any
                 come back? A restoration is as interesting as a removal,
                 because it means the disappearance was not a takedown.
  descendant     models in the surviving closure beneath those parents. Does a
                 derivative outlive its parent indefinitely, or does removal
                 propagate late and by hand?
  control        models with no unresolvable ancestry, matched on download
                 decile. Without this a background removal rate is invisible
                 and every transition looks like propagation.

Each round records presence, the revision hash, downloads and last-modified.
The revision hash is what separates a rename from a deletion: a repository that
vanishes while its hash reappears elsewhere was renamed, and counting that as a
takedown would inflate every downstream number.

Courtesy is the binding constraint, not compute. The panel is sized so a round
costs a few hundred requests at \\num{1.5} per second, which is the rate the
platform tolerated for six hours; the earlier ten-per-second attempt was
rate-limited into uselessness and is why this file exists in this shape.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

API = "https://huggingface.co/api/models/"
UA = "usenix-sec27-retraction-study (academic longitudinal panel; read-only)"
RESULTS = Path(__file__).parent.parent / "eval" / "results"
PANEL = RESULTS / "panel.json"
ROUNDS = RESULTS / "panel_rounds.jsonl"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


# ------------------------------------------------------------------ sampling


def build_panel(census_path: Path, removals_path: Path, closure_path: Path,
                per_stratum: int, seed: int) -> dict:
    census = json.loads(census_path.read_text())
    removals = json.loads(removals_path.read_text())
    downloads = {r["model_id"]: r["downloads"] for r in census["rows"]}

    unresolvable = sorted({r["id"] for r in removals["results"]
                           if r["state"] in ("absent", "restricted")})
    orphan = removals.get("orphan_children", {})
    descendants = sorted({c for v in orphan.values() for c in v})
    tainted = set(descendants)

    clean = [m for m in downloads if m not in tainted]

    rng = random.Random(seed)
    # Control is matched on download decile so that a difference in observed
    # removal rate is not just a difference in popularity.
    def decile(m):
        d = downloads.get(m, 0)
        return 0 if d <= 0 else min(9, len(str(int(d))) - 1)

    want = defaultdict(int)
    for m in descendants[:per_stratum * 4]:
        want[decile(m)] += 1
    control: list = []
    by_dec = defaultdict(list)
    for m in clean:
        by_dec[decile(m)].append(m)
    for d, n in want.items():
        pool = by_dec.get(d, [])
        rng.shuffle(pool)
        control.extend(pool[:n])

    panel = {
        "unresolvable": rng.sample(unresolvable,
                                   min(per_stratum, len(unresolvable))),
        "descendant": rng.sample(descendants,
                                 min(per_stratum, len(descendants))),
        "control": control[:per_stratum],
    }
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "sources": {
            "census": census_path.name,
            "removals": removals_path.name,
        },
        "strata": {k: len(v) for k, v in panel.items()},
        "members": panel,
    }


# -------------------------------------------------------------------- probing


class Prober:
    """Same discipline as probe_full: slow, single-threaded, gives up early."""

    def __init__(self, rate: float = 1.5, abort_after: int = 10):
        self.interval = 1.0 / rate
        self.abort_after = abort_after
        self.throttles = 0
        self._last = 0.0

    def _get(self, model_id: str):
        url = API + urllib.parse.quote(model_id, safe="/")
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            r = urllib.request.urlopen(req, timeout=30)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, None

    def status(self, model_id: str) -> dict:
        now = time.monotonic()
        wait = self._last + self.interval - now
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        try:
            code, j = self._get(model_id)
        except Exception as e:
            return {"state": "error", "err": type(e).__name__}
        if code == 200:
            return {"state": "present", "sha": j.get("sha"),
                    "downloads": j.get("downloads"),
                    "lastModified": j.get("lastModified"),
                    "gated": j.get("gated"), "private": j.get("private")}
        if code in (401, 403):
            return {"state": "unresolvable", "code": code}
        if code == 404:
            return {"state": "absent", "code": 404}
        if code == 429:
            self.throttles += 1
            time.sleep(60.0)
            if self.throttles >= self.abort_after:
                raise RuntimeError("rate limited; aborting round")
            return {"state": "throttled", "code": 429}
        return {"state": "other", "code": code}


def run_round(panel: dict, rate: float) -> dict:
    p = Prober(rate)
    obs: dict = {}
    t0 = time.time()
    aborted = None
    try:
        for stratum, members in panel["members"].items():
            for m in members:
                obs[m] = {"stratum": stratum, **p.status(m)}
    except RuntimeError as e:
        aborted = str(e)

    counts: dict = defaultdict(lambda: defaultdict(int))
    for m, o in obs.items():
        counts[o["stratum"]][o["state"]] += 1

    return {
        "round_utc": datetime.now(timezone.utc).isoformat(),
        "commit": _commit(),
        "elapsed_s": time.time() - t0,
        "probed": len(obs),
        "throttles": p.throttles,
        "aborted": aborted,
        "counts": {k: dict(v) for k, v in counts.items()},
        "observations": obs,
    }


def diff_last_two() -> dict:
    """Transitions between the two most recent rounds, if there are two."""
    if not ROUNDS.exists():
        return {}
    rounds = [json.loads(l) for l in ROUNDS.read_text().splitlines() if l.strip()]
    if len(rounds) < 2:
        return {"rounds": len(rounds), "note": "need two rounds for a diff"}
    a, b = rounds[-2], rounds[-1]
    moves: dict = defaultdict(int)
    sha_changed = []
    for m, o in b["observations"].items():
        prev = a["observations"].get(m)
        if not prev:
            continue
        if prev["state"] != o["state"]:
            moves[f'{o["stratum"]}: {prev["state"]} -> {o["state"]}'] += 1
        if (prev.get("sha") and o.get("sha") and prev["sha"] != o["sha"]):
            sha_changed.append(m)
    return {"rounds": len(rounds), "from": a["round_utc"], "to": b["round_utc"],
            "transitions": dict(moves), "revision_changed": len(sha_changed)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true",
                    help="(re)build the panel from the census and probe")
    ap.add_argument("--per-stratum", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20270126)
    ap.add_argument("--rate", type=float, default=1.5)
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    ap.add_argument("--removals", type=Path,
                    default=RESULTS / "removals_full.json")
    ap.add_argument("--closure", type=Path,
                    default=RESULTS / "closure_real.json")
    a = ap.parse_args()

    if a.build or not PANEL.exists():
        panel = build_panel(a.census, a.removals, a.closure,
                            a.per_stratum, a.seed)
        PANEL.write_text(json.dumps(panel, indent=1))
        print("panel built:", panel["strata"], flush=True)
    else:
        panel = json.loads(PANEL.read_text())

    n = sum(len(v) for v in panel["members"].values())
    print(f"round over {n} models at {a.rate}/s "
          f"(~{n/a.rate/60:.0f} min)", flush=True)
    r = run_round(panel, a.rate)
    with ROUNDS.open("a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r["counts"], indent=1))
    d = diff_last_two()
    if d:
        print("diff:", json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
