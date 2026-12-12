"""A control with power against the reading that would sink the archival floor.

`archive_oracle.py` rests the floor on one inference: a CDX record of HTTP 200
at `huggingface.co/owner/name` means that repository served content. The
competing reading is that the 200 is a *soft 404* --- the hub answering a
not-found page with a success status, which a crawler would record as 200 and
the oracle would read as existence.

The oracle's never-existed arm cannot refute this. A name nobody ever published
is a name no crawler ever visited, so it returns no capture whatever the hub's
status semantics are; zero hits out of ninety-one is the expected result under
*both* hypotheses, and a control that cannot come out the other way has no
power. Its true target is a different error --- an archive fabricating or
misattributing a capture --- which is worth bounding but is not this one.

Two arms here do have power, and they attack the reading from opposite ends.

  origin    What does the hub answer *today* at the HTML path for a name that
            has never existed? If the answer is a hard 404, then a recorded 200
            cannot have been a not-found page, and the soft-404 reading is dead
            at the origin. This arm also settles a mismatch we should have
            stated outright: the probe's 401 comes from the API detail endpoint
            while the archive's 200 concerns the HTML page, so the same names
            are also fetched at the HTML path to show the two endpoints agree.

  capture   What was actually served? For the parents the floor rests on, the
            archived response body is re-fetched from the Wayback Machine and
            adjudicated: a not-found body under a 200 is a soft 404 caught in
            the act, and the live-and-archived parents supply a positive
            control for the same classifier, since those bodies are known to be
            real model pages.

The second arm is the one that binds. It runs on the treatment population
itself rather than on a synthetic stand-in, so a soft-404 regime that existed
in 2023 and not today cannot hide from it.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from archive_oracle import RESULTS, UA, _commit, wilson

HUB_HTML = "https://huggingface.co/"
HUB_API = "https://huggingface.co/api/models/"
WAYBACK = "https://web.archive.org/web/{stamp}id_/https://huggingface.co/{mid}"

# Markers the hub puts on a page that resolves to no repository. Matching is
# case-insensitive and deliberately narrow: a false `not_found` here would
# manufacture the very finding this script exists to rule out.
NOT_FOUND = (
    "sorry, we can't find the page",
    "we couldn't find the page",
    "404 - page not found",
    "page not found",
    "entry not found",
    "repository not found",
)
# Markers that only a real repository page carries.
MODEL_PAGE = (
    "model card",
    "files and versions",
    "downloads last month",
    "use this model",
    "<h1",
)


class Fetcher:
    """Serialised and paced. The rate is fixed here for the reason the ethics
    appendix gives, and a transport failure is a missing observation."""

    def __init__(self, delay: float = 1.5, timeout: float = 45.0) -> None:
        self.delay, self.timeout = delay, timeout
        self.requests = self.errors = 0
        self._last = 0.0

    def get(self, url: str) -> tuple[int | str, bytes]:
        gap = self.delay - (time.time() - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.time()
        self.requests += 1
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            # A status is an answer, including 401 and 404; read the body too,
            # since a soft 404 is precisely a mismatch between the two.
            try:
                return e.code, e.read()
            except Exception:
                return e.code, b""
        except Exception as e:
            self.errors += 1
            return f"error:{type(e).__name__}", b""


def classify_body(mid: str, body: bytes) -> str:
    """Did this response serve a repository, or say there is none?"""
    if not body:
        return "empty"
    text = body.decode("utf-8", "replace").lower()
    if any(m in text for m in NOT_FOUND):
        return "not_found_body"
    owner, _, name = mid.partition("/")
    if name and re.search(re.escape(name.lower()), text):
        if any(m in text for m in MODEL_PAGE):
            return "served_repository"
        return "names_repository"
    return "indeterminate"


def synthetic_names(n: int, rng: random.Random, live_owners: list[str]
                    ) -> list[str]:
    out = []
    for i in range(n):
        tok = "".join(rng.choice("abcdef0123456789") for _ in range(10))
        if i % 2 == 0 and live_owners:
            out.append(f"{rng.choice(live_owners)}/never-existed-{tok}")
        else:
            out.append(f"nonexistent-owner-{tok}/never-existed-{tok}")
    return out


def origin_arm(f: Fetcher, never: list[str], removed: list[str],
               live: list[str]) -> dict:
    """The hub's status semantics, read off the hub rather than assumed.

    Three populations at the HTML path: names that never existed, names the API
    answers 401 for, and names the API answers 200 for. The first tells us
    whether a not-found page can carry a 200; the second and third tell us
    whether the HTML path and the API path agree, which is the endpoint
    mismatch the archival arm otherwise leaves unstated.
    """
    out = {}
    for label, ids in (("never_existed", never), ("api_401", removed),
                       ("api_200", live)):
        rows = []
        for mid in ids:
            status, body = f.get(HUB_HTML + urllib.parse.quote(mid, safe="/"))
            rows.append({"id": mid, "status": status,
                         "body": classify_body(mid, body)})
        codes = Counter(str(r["status"]) for r in rows)
        bodies = Counter(r["body"] for r in rows)
        answered = [r for r in rows if not str(r["status"]).startswith("error")]
        soft = [r for r in answered
                if str(r["status"]) == "200" and r["body"] == "not_found_body"]
        out[label] = {
            "n": len(ids), "answered": len(answered),
            "status_codes": dict(codes), "body_classes": dict(bodies),
            "soft_404s": len(soft),
            "soft_404_rate_ci95": wilson(len(soft), len(answered)),
        }
    return out


def score_captures(rows: list) -> dict:
    """Adjudicate re-fetched captures, counting only what was retrieved.

    A non-200 from the archive is a capture we could not retrieve, not a page
    the hub once served: what comes back is the archive's own error, which
    echoes the requested URL and therefore matches on the name. Scoring those
    as repository renders counts a failure to retrieve as evidence, and scoring
    them in the soft-404 denominator claims a page we never saw. Both go to
    `unretrieved`, the same treatment the probe gives a missing observation.
    """
    answered = [r for r in rows if not str(r["status"]).startswith("error")]
    got = [r for r in answered if r["status"] == 200]
    soft = [r for r in got if r["verdict"] == "not_found_body"]
    real = [r for r in got
            if r["verdict"] in ("served_repository", "names_repository")]
    return {
        "n": len(rows), "answered": len(answered), "retrieved": len(got),
        "unretrieved": dict(Counter(str(r["status"]) for r in answered
                                    if r["status"] != 200)),
        "classes": dict(Counter(r["verdict"] for r in got)),
        "soft_404s": len(soft),
        "soft_404_rate": len(soft) / len(got) if got else 0.0,
        "soft_404_rate_ci95": wilson(len(soft), len(got)),
        "served_repository": len(real),
        "indeterminate": sum(1 for r in got if r["verdict"] == "indeterminate"),
        "detail": rows,
    }


def capture_arm(f: Fetcher, detail: dict, n_treat: int, n_ctrl: int,
                rng: random.Random) -> dict:
    """Re-fetch what the crawler actually stored, and adjudicate it.

    Treatment is the archived-200 parents the floor rests on. The control is
    archived-200 parents that resolve today: their captures are known to be
    real repository pages, so the classifier's behaviour on them is its
    sensitivity, measured on the same instrument rather than asserted.
    """
    def pick(pred, k):
        pool = sorted(m for m, v in detail.items()
                      if v.get("verdict") == "archived" and pred(v["arm"]))
        rng.shuffle(pool)
        return pool[:k] if k else pool

    treat = pick(lambda a: a.startswith("unresolvable"), n_treat)
    ctrl = pick(lambda a: a.startswith("resolving"), n_ctrl)

    out = {}
    for label, ids in (("archived_unresolvable", treat),
                       ("archived_resolving", ctrl)):
        rows = []
        for mid in ids:
            stamp = detail[mid]["last_ok"]
            status, body = f.get(WAYBACK.format(
                stamp=stamp, mid=urllib.parse.quote(mid, safe="/")))
            rows.append({"id": mid, "stamp": stamp, "status": status,
                         "verdict": classify_body(mid, body),
                         "bytes": len(body)})
        out[label] = score_captures(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, default=RESULTS / "archive.json")
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    ap.add_argument("--n-origin", type=int, default=60)
    ap.add_argument("--n-treat", type=int, default=0,
                    help="0 = every archived-200 unresolvable parent")
    ap.add_argument("--n-ctrl", type=int, default=60)
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--out", type=Path,
                    default=RESULTS / "archive_control.json")
    ap.add_argument("--rescore", action="store_true",
                    help="re-adjudicate the stored capture rows, no fetching")
    a = ap.parse_args()

    if a.rescore:
        prev = json.loads(a.out.read_text())
        prev["archived_capture_bodies"] = {
            k: score_captures(v["detail"])
            for k, v in prev["archived_capture_bodies"].items()}
        a.out.write_text(json.dumps(prev, indent=1))
        print("rescored from stored captures", file=sys.stderr)
        return

    arc = json.loads(a.archive.read_text())
    detail = arc["detail"]
    rng = random.Random(a.seed)

    live_owners = sorted({m.split("/", 1)[0] for m, v in detail.items()
                          if v["arm"].startswith("resolving")})
    never = synthetic_names(a.n_origin, rng, live_owners)
    removed = [m for m, v in detail.items() if v["arm"].startswith("unresolv")]
    live = [m for m, v in detail.items() if v["arm"].startswith("resolving")]
    rng.shuffle(removed)
    rng.shuffle(live)

    f = Fetcher(delay=a.delay)
    started = time.time()
    origin = origin_arm(f, never, removed[:a.n_origin], live[:a.n_origin])
    print("origin arm done:", json.dumps(
        {k: v["status_codes"] for k, v in origin.items()}), file=sys.stderr)
    captures = capture_arm(f, detail, a.n_treat, a.n_ctrl, rng)

    out = {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "requests_issued": f.requests, "transport_errors": f.errors,
            "delay_s": a.delay, "seed": a.seed,
            "wall_clock_s": round(time.time() - started, 1),
        },
        "origin_status_semantics": origin,
        "archived_capture_bodies": captures,
        "reading": (
            "the floor's inference survives only if a recorded 200 could not "
            "have been a not-found page: the origin arm tests that at the hub "
            "today and the capture arm tests it on the stored responses the "
            "floor is actually computed from"),
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out} ({f.requests} requests, {f.errors} errors)")
    for label, v in captures.items():
        print(f"{label}: {v['answered']}/{v['n']} answered, "
              f"{v['soft_404s']} soft-404 bodies, "
              f"{v['served_repository']} served a repository")


if __name__ == "__main__":
    main()
