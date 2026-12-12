"""An existence oracle outside the platform, and so a floor under the ceiling.

Every instrument in this paper so far asks the platform about the platform. That
is why the disappearance rate has only ever had a ceiling: the hub answers 401
for a repository it removed and 401 for one that never existed, so no question
put to the hub can separate them, and three attempts to put a floor underneath
the ceiling failed for that reason.

A public web archive is not the platform. If a third-party crawler recorded the
hub serving HTTP 200 at `huggingface.co/owner/name`, then that repository
existed and served content at the recorded time, whatever the hub says about it
now. A parent that is archived-200 and presently 401 therefore *was removed*.
That is a positive observation rather than an absence, so unlike everything in
`validate_probe.py` it establishes a floor rather than lowering a ceiling.

The instrument is one-sided in the opposite direction to the rest of the paper,
which is exactly why it is worth running. Its blindness is coverage: an archive
that never crawled a page cannot testify that the page existed, so `absent` is
uninformative and the floor is an undercount by an unknown factor. We therefore
run three arms and let the second one measure that factor:

  unresolvable  the treatment: parents the full probe found at 401, stratified
                head/tail by derivative-closure size so the floor can be
                reported per stratum. Archived-200 here is a confirmed removal.

  resolving     parents the probe found at 200. Each one exists by observation,
                so the archived-200 rate here IS the oracle's coverage --- its
                sensitivity, measured rather than assumed. Stratified the same
                way, because archival coverage is itself head-biased and the
                per-stratum figure is the honest statement of where this
                instrument can and cannot see.

  never_existed synthetic identifiers under live and dead owners. Each one has
                never named a repository, so any archived-200 here is a false
                positive and the rate bounds the floor's soundness.

Coverage-correcting the floor by the resolving arm gives an estimate of the true
removed share; we compute it and label it an estimate. The floor itself needs no
correction and is reported uncorrected, because a recorded 200 is evidence on
its own and does not become better or worse evidence when divided by anything.

Failure discipline follows the rest of the paper: the archive's CDX endpoint
answers slowly and sheds load with 5xx under it, and a query that fails is a
missing observation, never an `absent`. Errors are counted, excluded from every
denominator, and reported.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path
from queue import Queue

RESULTS = Path(__file__).parent.parent / "eval" / "results"
UA = "retraction-closure-research/1.0 (measurement study; contact in paper)"
CDX = "http://web.archive.org/cdx/search/cdx"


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


class Archive:
    """Serialised, rate-limited CDX client. Retries only on transport failure."""

    def __init__(self, delay: float = 1.5, timeout: float = 60.0,
                 retries: int = 1):
        self.delay, self.timeout, self.retries = delay, timeout, retries
        self.requests = self.errors = 0
        self._last = 0.0
        self._lock = threading.Lock()

    def _pace(self) -> None:
        with self._lock:
            gap = self.delay - (time.time() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.time()
            self.requests += 1

    def last_ok_capture(self, mid: str) -> tuple[str, str | None]:
        """Most recent capture where the hub answered the crawler with a 200.

        `statuscode` in the CDX index is the status the *origin* returned when
        the crawl happened, not the archive's own. Filtering on 200 therefore
        asks precisely the question we need: did this identifier ever serve a
        page? `limit=-1` takes the newest such capture, which dates the latest
        moment the repository is known to have been alive.
        """
        url = "huggingface.co/" + mid
        q = (f"{CDX}?url={urllib.parse.quote(url, safe='')}&output=json"
             "&fl=timestamp,statuscode&filter=statuscode:200&limit=-1")
        for attempt in range(self.retries + 1):
            self._pace()
            req = urllib.request.Request(q, headers={"User-Agent": UA})
            try:
                body = urllib.request.urlopen(req, timeout=self.timeout).read()
            except urllib.error.HTTPError as e:
                # 429/5xx are the archive shedding load, not an answer.
                if attempt < self.retries:
                    time.sleep(5.0 * (attempt + 1))
                    continue
                self.errors += 1
                return "error", f"http_{e.code}"
            except Exception as e:
                if attempt < self.retries:
                    time.sleep(5.0 * (attempt + 1))
                    continue
                self.errors += 1
                return "error", type(e).__name__
            text = body.decode("utf-8", "replace").strip()
            if not text or text == "[]":
                return "absent", None
            try:
                rows = json.loads(text)
            except Exception:
                self.errors += 1
                return "error", "unparseable"
            data = [r for r in rows if r and r[0] != "timestamp"]
            if not data:
                return "absent", None
            return "archived", data[-1][0]
        self.errors += 1
        return "error", "exhausted"


def _closure_index(census_path: Path):
    """Descendant closure over declared edges, as in validate_probe."""
    census = json.loads(census_path.read_text())
    kids: dict[str, list[str]] = defaultdict(list)
    for r in census["rows"]:
        for p in r["declared_parents"]:
            p = str(p).strip()
            if p.count("/") == 1:
                kids[p].append(r["model_id"])

    def closure(roots: list[str]) -> set[str]:
        seen: set[str] = set()
        stack = list(roots)
        while stack:
            for c in kids.get(stack.pop(), ()):
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return seen

    return closure, kids


def synthetic_controls(n: int, rng: random.Random, live_owners: list[str]
                       ) -> list[str]:
    """Identifiers that have never named a repository.

    Half sit under owners that exist and half under owners that do not, because
    an archive that indexes owner pages could in principle answer for the owner
    rather than the repository, and only the live-owner half tests that.
    """
    out = []
    for i in range(n):
        tok = "".join(rng.choice("abcdef0123456789") for _ in range(10))
        if i % 2 == 0 and live_owners:
            out.append(f"{rng.choice(live_owners)}/never-existed-{tok}")
        else:
            out.append(f"nonexistent-owner-{tok}/never-existed-{tok}")
    return out


def run_arm(arc: Archive, ids: list[str], label: str, workers: int,
            detail: dict, checkpoint: Path, lock: threading.Lock) -> dict:
    """Fetch one arm. Concurrency is bounded and pacing stays global."""
    tally: dict[str, int] = defaultdict(int)
    q: Queue = Queue()
    for mid in ids:
        q.put(mid)
    started = time.time()
    done = [0]

    def worker() -> None:
        while True:
            try:
                mid = q.get_nowait()
            except Exception:
                return
            verdict, stamp = arc.last_ok_capture(mid)
            with lock:
                detail[mid] = {"arm": label, "verdict": verdict,
                               "last_ok": stamp}
                tally[verdict] += 1
                done[0] += 1
                n = done[0]
                if n % 25 == 0 or n == len(ids):
                    print(f"  {label} {n}/{len(ids)} "
                          f"({arc.requests} req, {time.time()-started:.0f}s) "
                          + json.dumps(dict(tally)), file=sys.stderr,
                          flush=True)
                    checkpoint.write_text(json.dumps(detail, indent=1))
            q.task_done()

    threads = [threading.Thread(target=worker, daemon=True)
               for _ in range(max(1, workers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return dict(tally)


def _rate(detail: dict, arm: str) -> tuple[int, int, float, list[float]]:
    """Archived share of an arm, with errors excluded from the denominator."""
    rows = [v for v in detail.values() if v["arm"] == arm]
    obs = [v for v in rows if v["verdict"] != "error"]
    k = sum(1 for v in obs if v["verdict"] == "archived")
    n = len(obs)
    return k, n, (k / n if n else 0.0), wilson(k, n)


def _rate_over(detail: dict, ids) -> dict:
    """Archived share over an explicit id list, whatever arm each landed in.

    Phantoms are drawn from the unresolvable population, so most were already
    probed under a treatment label. Re-probing them under a second label would
    silently move them out of the arm the floor is computed from, so the control
    reads their existing verdicts instead of overwriting them.
    """
    rows = [detail[m] for m in ids if m in detail]
    obs = [v for v in rows if v["verdict"] != "error"]
    k = sum(1 for v in obs if v["verdict"] == "archived")
    n = len(obs)
    return {"archived": k, "observed": n, "rate": (k / n if n else 0.0),
            "ci95": wilson(k, n), "requested": len(ids),
            "errors": len(rows) - len(obs),
            "archived_ids": sorted(m for m in ids
                                   if detail.get(m, {}).get("verdict")
                                   == "archived")}


def aggregate(detail: dict, sizes: dict, pools: dict, meta: dict,
              phantoms: dict | None = None) -> dict:
    arms = {}
    for a in ("unresolvable_head", "unresolvable_tail", "resolving_head",
              "resolving_tail", "never_existed"):
        k, n, r, ci = _rate(detail, a)
        arms[a] = {"archived": k, "observed": n, "rate": r, "ci95": ci,
                   "errors": sum(1 for v in detail.values()
                                 if v["arm"] == a and v["verdict"] == "error")}

    fp_k, fp_n, fp_r, fp_ci = _rate(detail, "never_existed")

    # The floor. Head is exhaustive over the top-k by closure, so its archived
    # count transfers directly; the tail is sampled, so its *rate* transfers and
    # the count scales to the pool. We take the CI lower endpoint for the tail
    # so the floor stays a floor.
    h = arms["unresolvable_head"]
    t = arms["unresolvable_tail"]
    n_head, n_tail_pool = pools["unres_head"], pools["unres_tail_pool"]
    floor_pt = h["archived"] + t["rate"] * n_tail_pool
    floor_lo = h["archived"] + t["ci95"][0] * n_tail_pool
    probed = pools["probed"]

    # Coverage: what share of parents known to exist did the archive record?
    # This is the oracle's sensitivity, and dividing the floor by it gives an
    # estimate rather than a bound, which is why it is labelled one.
    cov_h, cov_t = arms["resolving_head"], arms["resolving_tail"]
    cov_pt = ((cov_h["rate"] * n_head + cov_t["rate"] * n_tail_pool)
              / (n_head + n_tail_pool)) if (n_head + n_tail_pool) else 0.0
    est = {}
    if cov_h["rate"] > 0 and cov_t["rate"] > 0:
        est_n = (h["archived"] / cov_h["rate"]
                 + (t["rate"] / cov_t["rate"]) * n_tail_pool)
        est = {"removed_models": est_n,
               "removed_share_of_probed": est_n / probed if probed else 0.0,
               "caveat": ("coverage-corrected point ESTIMATE, not a bound: it "
                          "assumes archival coverage of removed repositories "
                          "equals coverage of surviving ones, which is "
                          "untestable and probably false in both directions "
                          "--- a repository that lived briefly had less "
                          "chance of being crawled, while one notable enough "
                          "to be removed had more")}

    # A second false-positive control, and the harder one. Synthetic names were
    # never written down by anyone, so nothing ever linked them and an archive
    # miss is close to guaranteed; a confirmed phantom is a string a real
    # uploader typed into a real metadata field, plausible enough to be
    # referenced, and still never a repository. If the oracle fires there it
    # fires on the population the floor is drawn from.
    ph = {}
    if phantoms:
        for label, ids in phantoms.items():
            ph[label] = _rate_over(detail, ids)

    # Deflate the floor by the pooled control's *upper* endpoint. A floor that
    # ignores the possibility that its own oracle fires spuriously is a floor on
    # the assumption that the oracle is perfect, which is not what was measured:
    # what was measured is zero firings, and zero firings out of a finite sample
    # bounds the rate rather than zeroing it.
    #
    # Only labels whose never-existed claim is itself corroborated may pool in.
    # `offline_suspected` may not: it is a suspicion the live catalogue sustains
    # about half the time, so an archived capture there is likelier that
    # detector being wrong about a name that did exist than this one being wrong
    # about a name that did not. Charging it here would deflate the floor using
    # another instrument's error rate.
    CONTROL_LABELS = ("live_confirmed",)
    ctrl_ids = ([m for m, v in detail.items() if v["arm"] == "never_existed"]
                + sorted({m for lab in CONTROL_LABELS
                          for m in phantoms.get(lab, ())}))
    def _deflate(ids: list) -> dict:
        pool = _rate_over(detail, ids)
        hi = pool["ci95"][1]
        return {
            "control": pool, "fpr_hi": hi,
            "floor": (max(0.0, h["archived"] - hi * h["observed"])
                      + max(0.0, t["ci95"][0] - hi) * n_tail_pool),
        }

    strict = _deflate(ctrl_ids)
    # The alternative a reader is entitled to see. Pooling the suspected arm as
    # well is the choice least favourable to us, and reporting only the one we
    # prefer would leave the decision looking like it was made after seeing
    # which way it moved the headline.
    wide = _deflate(sorted(set(ctrl_ids)
                           | set(phantoms.get("offline_suspected", ()))))
    pooled = strict["control"]
    fpr_hi = strict["fpr_hi"]
    floor_fpr = strict["floor"]

    return {
        "arms": arms,
        "false_positive_rate": {"archived": fp_k, "observed": fp_n,
                                "rate": fp_r, "ci95": fp_ci},
        "phantom_control": ph,
        "coverage": {"pooled": cov_pt,
                     "head": cov_h["rate"], "tail": cov_t["rate"],
                     "interpretation": ("share of parents known to exist for "
                                        "which the archive holds a 200 "
                                        "capture; this is the oracle's "
                                        "measured sensitivity")},
        "floor": {
            "confirmed_removed_in_head": h["archived"],
            "head_exhaustive_n": n_head,
            "tail_rate": t["rate"], "tail_rate_ci95": t["ci95"],
            "tail_pool": n_tail_pool,
            "population_point": floor_pt,
            "population_lower": floor_lo,
            "share_of_probed_point": floor_pt / probed if probed else 0.0,
            "share_of_probed_lower": floor_lo / probed if probed else 0.0,
            "population_lower_fpr_corrected": floor_fpr,
            "share_of_probed_lower_fpr_corrected": (
                floor_fpr / probed if probed else 0.0),
            "pooled_control": pooled,
            "pooled_fpr_upper": fpr_hi,
            "alt_pooling_with_suspected": {
                "control": wide["control"],
                "fpr_upper": wide["fpr_hi"],
                "population_lower_fpr_corrected": wide["floor"],
                "share_of_probed": wide["floor"] / probed if probed else 0.0,
                "note": ("the same deflation charging the archive for the "
                         "offline detector's suspicions as well; reported so "
                         "the control choice is visible rather than implicit"),
            },
            "meaning": ("an archived-200 parent served content at the recorded "
                        "time and answers 401 now, so it was removed; this is "
                        "a lower confidence bound on the disappearance rate, "
                        "taking the tail rate at its interval's lower endpoint "
                        "and, in the fpr_corrected variant, deflating both arms "
                        "by the pooled control's 95% upper false-positive rate"),
        },
        "estimate_coverage_corrected": est,
        "provenance": meta,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    ap.add_argument("--removals", type=Path,
                    default=RESULTS / "removals_full.json")
    ap.add_argument("--head-k", type=int, default=150)
    ap.add_argument("--tail-n", type=int, default=200)
    ap.add_argument("--live-n", type=int, default=150,
                    help="resolving parents per stratum (coverage arm)")
    ap.add_argument("--ctrl-n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--out", type=Path, default=RESULTS / "archive.json")
    ap.add_argument("--validation", type=Path,
                    default=RESULTS / "validation.json",
                    help="source of the phantom sets used as a second "
                         "false-positive control")
    ap.add_argument("--resume", type=Path, default=None,
                    help="reuse verdicts from a previous run's detail block "
                         "and probe only what is missing")
    a = ap.parse_args()

    rem = json.loads(a.removals.read_text())
    unres = [r["id"] for r in rem["results"] if r["state"] == "restricted"]
    present = [r["id"] for r in rem["results"] if r["state"] == "present"]
    probed = rem["totals"]["probed"]

    closure, _ = _closure_index(a.census)
    sizes = {p: len(closure([p])) for p in unres}
    ranked = sorted(unres, key=lambda p: (-sizes[p], p))
    u_head, u_tail_pool = ranked[:a.head_k], ranked[a.head_k:]

    # The coverage arm is split at the same closure size that splits the
    # treatment, not at the same rank. Matching on rank would put resolving
    # parents with far larger closures in the "head" and measure coverage on a
    # stratum the treatment does not contain.
    thresh = sizes[u_head[-1]] if u_head else 0
    psizes = {p: len(closure([p])) for p in present}
    p_head_pool = [p for p in present if psizes[p] >= thresh]
    p_tail_pool = [p for p in present if psizes[p] < thresh]

    rng = random.Random(a.seed)
    u_tail = rng.sample(u_tail_pool, min(a.tail_n, len(u_tail_pool)))
    p_head = rng.sample(p_head_pool, min(a.live_n, len(p_head_pool)))
    p_tail = rng.sample(p_tail_pool, min(a.live_n, len(p_tail_pool)))
    owners = sorted({m.split("/")[0] for m in present if "/" in m})
    ctrl = synthetic_controls(a.ctrl_n, rng, owners[:2000])

    phantoms = {}
    if a.validation.exists():
        v = json.loads(a.validation.read_text())
        ls = v.get("live_sample", {}).get("detail", {})
        phantoms["live_confirmed"] = sorted(
            m for m, d in ls.items()
            if d.get("arm") in ("head", "tail")
            and str(d.get("verdict", "")).startswith("phantom"))
        phantoms["offline_suspected"] = sorted(
            m for m, d in v.get("detail", {}).items()
            if d.get("verdict") == "phantom_suspected")

    arc = Archive(a.delay, a.timeout)
    detail: dict = {}
    # Requests already spent on the verdicts we are resuming. Reporting only
    # this session's count would let a recompute pass, which issues none, erase
    # the load the measurement actually put on the index.
    prior_reqs = prior_errs = 0
    if a.resume and a.resume.exists():
        prior = json.loads(a.resume.read_text())
        detail.update(prior.get("detail", prior))
        pp = prior.get("provenance", {})
        prior_errs = pp.get("transport_errors", 0)
        # A bare `.partial.json` checkpoint is a verdict map with no provenance
        # block, so reading the count out of it yields zero and silently
        # understates the load this measurement put on a public index. Every
        # verdict cost at least one query, so the verdict count is a sound
        # floor to fall back on -- and an ethics disclosure must err high.
        prior_reqs = max(pp.get("requests_issued", 0), len(detail))
        print(f"resumed {len(detail)} verdicts from {a.resume.name}",
              file=sys.stderr)
    lock = threading.Lock()
    ck = a.out.with_suffix(".partial.json")
    started = time.time()

    # Phantoms sit inside the unresolvable population, so most are already
    # probed. Only the remainder needs a request, and it goes in under its own
    # label so no treatment arm loses a member to the control.
    ph_todo = sorted({m for ids in phantoms.values() for m in ids}
                     - set(detail) - set(u_head) - set(u_tail))

    tallies = {}
    for ids, label in ((u_head, "unresolvable_head"),
                       (u_tail, "unresolvable_tail"),
                       (p_head, "resolving_head"),
                       (p_tail, "resolving_tail"),
                       (ctrl, "never_existed"),
                       (ph_todo, "phantom_control")):
        todo = [m for m in ids if m not in detail]
        print(f"{label}: {len(todo)} (of {len(ids)})",
              file=sys.stderr, flush=True)
        tallies[label] = run_arm(arc, todo, label, a.workers, detail, ck, lock)

    meta = {
        "commit": _commit(), "python": platform.python_version(),
        "platform": platform.platform(),
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": CDX, "query": "filter=statuscode:200&limit=-1",
        "requests_issued": arc.requests + prior_reqs,
        "transport_errors": arc.errors + prior_errs,
        "requests_this_session": arc.requests,
        "seed": a.seed, "delay_s": a.delay, "workers": a.workers,
        "timeout_s": a.timeout, "closure_split_at": thresh,
        "coverage_pools": {"head": len(p_head_pool), "tail": len(p_tail_pool)},
        "wall_clock_s": round(time.time() - started, 1),
        "tallies": tallies,
        "description": ("third-party web archive queried for a capture in "
                        "which the hub answered 200 for each identifier; "
                        "archived-200 plus present-401 implies removal"),
    }
    out = aggregate(detail, sizes,
                    {"unres_head": len(u_head),
                     "unres_tail_pool": len(u_tail_pool),
                     "probed": probed}, meta, phantoms)
    out["detail"] = detail
    a.out.write_text(json.dumps(out, indent=1))

    f, c = out["floor"], out["coverage"]
    print(f"\ncoverage (known-existing): pooled {c['pooled']*100:.1f}% "
          f"(head {c['head']*100:.1f}%, tail {c['tail']*100:.1f}%)")
    print(f"false positives on never-existed: "
          f"{out['false_positive_rate']['archived']}/"
          f"{out['false_positive_rate']['observed']}")
    for label, r in out.get("phantom_control", {}).items():
        print(f"false positives on {label} phantoms: "
              f"{r['archived']}/{r['observed']} "
              f"(requested {r['requested']}, {r['errors']} unanswered)"
              + (f"  {r['archived_ids']}" if r["archived_ids"] else ""))
    print(f"confirmed removed in head: {f['confirmed_removed_in_head']}"
          f"/{f['head_exhaustive_n']}")
    print(f"floor: >= {f['population_lower']:.0f} models "
          f"({f['share_of_probed_lower']*100:.2f}% of probed), "
          f"point {f['population_point']:.0f} "
          f"({f['share_of_probed_point']*100:.2f}%)")
    print(f"floor, deflated by pooled control FPR upper "
          f"{f['pooled_fpr_upper']*100:.1f}% "
          f"({f['pooled_control']['archived']}/"
          f"{f['pooled_control']['observed']}): "
          f">= {f['population_lower_fpr_corrected']:.0f} models "
          f"({f['share_of_probed_lower_fpr_corrected']*100:.2f}%)")


if __name__ == "__main__":
    main()
