"""Adjudicating the unresolvable-parent population.

The probe learns that a declared parent name is not publicly resolvable. That
is not the same as learning that a repository was removed, and the gap is the
single largest threat to the removal measurement's validity: a `base_model:`
value is free text, so a name that never identified a repository answers 401
exactly as a deleted one does. The platform's inability to separate the two is
the paper's thesis; using the undifferentiated population as a count of
removals would be an error.

This module supplies the missing adjudication. It assigns each unresolvable
parent evidence from signals that are independent of the platform's response.
The evidence is one-sided: it can confirm that a name was never a repository
and can never confirm that it was, so what comes out is a ceiling on the
disappearance rate with no floor under it. We tried to build the floor and
failed; `corroboration_arm` records that failure rather than deleting it.

  variant-of-live (phantom evidence)
      A live census model under the SAME owner differs from the probed name by
      one affix drawn from the families hubs use for official release variants
      (-it, -pt, -Instruct, -base, the Meta- prefix), or by case alone. The
      parsimonious reading is that uploaders wrote a family name or a
      remembered name, not that the owner deleted the bare form and kept the
      decorated ones. The affix families matter: a *derivative* suffix (-GGUF,
      -AWQ, -4bit) under a *different* owner is what a genuinely deleted parent
      looks like, and must not fire this signal.

  self-referential declaration (phantom evidence)
      A child of P is itself the canonical variant of P -- google/gemma-3-12b-pt
      declaring google/gemma-3-12b. A repository does not descend from a
      shorthand of its own name; this is metadata noise, not lineage.

  name-derived children (existence evidence)
      A child whose own identifier is mechanically derived from P's name, under
      a different owner: mradermacher/Foo-GGUF from owner/Foo. Community
      requantizers generate the repository name from the artifact they actually
      fetched, so a name-derived child is third-party evidence, produced by an
      automated pipeline, that P was fetchable when the child was built. A
      typist can invent a name; a quantization pipeline cannot invent a
      download.

  independent declarers (existence evidence)
      Children under k distinct owner accounts. Independent uploaders
      converging on the same string is unlikely under a typo model.

Phantom evidence is treated as a veto, because both phantom signals also
explain the existence evidence: if the name is a family shorthand, children
will be name-derived from it and several uploaders will use it.

The offline pass can only see variants that fall inside the census sample, so
the phantom count it produces is a floor, not a rate. The --live-sample pass
supplies the rate. For a seeded uniform sample of unresolvable parents it asks
the hub which models the SAME owner publishes under a matching name, and fires
the veto when one of them differs from the probed name by a single official
affix. That question is answered from the owner's live catalogue rather than
from our sample, so it is unbiased with respect to census coverage.

The same protocol runs against a control arm drawn from parents that DID
resolve. Every member of that arm is known to exist, so any veto it fires is a
false positive, and the control arm measures the discriminator's specificity
instead of assuming it.

Read-only.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

RESULTS = Path(__file__).parent.parent / "eval" / "results"

# Affixes hubs use for official release variants of one base name. A parent
# differing from a live same-owner model by one of these is a shorthand.
OFFICIAL_SUFFIX = ("-it", "-pt", "-hf", "-HF", "-instruct", "-Instruct",
                   "-base", "-Base", "-chat", "-Chat", "-sft", "-SFT",
                   "-pretrain", "-Pretrain", "-preview", "-Preview")
OFFICIAL_PREFIX = ("Meta-", "meta-")

# Affixes that mark a *derivative*. A live model under a different owner
# carrying one of these is evidence the parent existed, never that it did not.
DERIVATIVE_SUFFIX = ("-GGUF", "-gguf", "-AWQ", "-awq", "-GPTQ", "-gptq",
                     "-exl2", "-exl3", "-mlx", "-MLX", "-4bit", "-8bit",
                     "-bnb-4bit", "-i1", "-int4", "-int8", "-fp8", "-AutoAWQ")


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _split(mid: str) -> tuple[str, str]:
    owner, _, name = mid.partition("/")
    return owner, name


def official_variants(mid: str) -> set:
    """Same-owner names differing by one official release affix."""
    owner, name = _split(mid)
    out = set()
    for suf in OFFICIAL_SUFFIX:
        out.add(f"{owner}/{name}{suf}")
        if name.endswith(suf) and len(name) > len(suf):
            out.add(f"{owner}/{name[:-len(suf)]}")
    for pre in OFFICIAL_PREFIX:
        out.add(f"{owner}/{pre}{name}")
        if name.startswith(pre) and len(name) > len(pre):
            out.add(f"{owner}/{name[len(pre):]}")
    out.discard(mid)
    return out


def name_derived(parent: str, child: str) -> bool:
    """Child identifier mechanically generated from the parent's name."""
    p_owner, p_name = _split(parent)
    c_owner, c_name = _split(child)
    if c_owner == p_owner:
        return False                     # same-owner reuse is not third-party
    pn, cn = p_name.lower(), c_name.lower()
    if len(pn) < 6:
        return False                     # short names collide by chance
    return cn.startswith(pn) or cn.endswith(pn) or pn in cn


def adjudicate(census_path: Path, removals_path: Path) -> dict:
    census = json.loads(census_path.read_text())
    live = {r["model_id"] for r in census["rows"]}
    live_ci = {m.lower() for m in live}

    rem = json.loads(removals_path.read_text())
    children = rem["orphan_children"]
    unresolvable = [r["id"] for r in rem["results"] if r["state"] == "restricted"]
    probed = rem["totals"]["probed"]

    verdicts: dict = {}
    tally: dict = defaultdict(int)
    evidence_tally: dict = defaultdict(int)

    for p in unresolvable:
        kids = children.get(p, [])
        owners = {_split(c)[0] for c in kids}

        variants = sorted(official_variants(p) & live)
        case_twin = (p.lower() in live_ci and p not in live)
        self_ref = [c for c in kids if c in official_variants(p)]
        derived = [c for c in kids if name_derived(p, c)]

        if variants or case_twin or self_ref:
            v = "phantom_suspected"
        elif len(owners) >= 2 or derived:
            v = "corroborated_existed"
        else:
            v = "undetermined"

        tally[v] += 1
        if variants:
            evidence_tally["live_official_variant"] += 1
        if case_twin:
            evidence_tally["case_twin_of_live"] += 1
        if self_ref:
            evidence_tally["self_referential_child"] += 1
        if derived:
            evidence_tally["name_derived_child"] += 1
        if len(owners) >= 2:
            evidence_tally["multi_owner_declarers"] += 1

        verdicts[p] = {
            "verdict": v,
            "n_children": len(kids),
            "n_distinct_owners": len(owners),
            "live_official_variants": variants[:4],
            "case_twin": case_twin,
            "self_referential_children": self_ref[:4],
            "name_derived_children": len(derived),
        }

    n = len(unresolvable)
    phantom = tally["phantom_suspected"]
    corrob = tally["corroborated_existed"]
    undet = tally["undetermined"]

    # Closure attributable to each class, on the declared graph.
    parents_of = {}
    for r in census["rows"]:
        ps = [str(x).strip() for x in r["declared_parents"]
              if str(x).strip().count("/") == 1]
        if ps:
            parents_of[r["model_id"]] = ps
    kids_of = defaultdict(list)
    for c, ps in parents_of.items():
        for q in ps:
            kids_of[q].append(c)

    def closure(roots):
        from collections import deque
        seen, q = set(), deque(roots)
        while q:
            cur = q.popleft()
            for ch in kids_of.get(cur, ()):
                if ch not in seen:
                    seen.add(ch)
                    q.append(ch)
        return seen

    by_verdict = defaultdict(list)
    for p, d in verdicts.items():
        by_verdict[d["verdict"]].append(p)

    clos_all = closure(unresolvable)
    clos_corrob = closure(by_verdict["corroborated_existed"])
    clos_notphantom = closure(by_verdict["corroborated_existed"]
                              + by_verdict["undetermined"])

    sizes = sorted(len(closure([p])) for p in unresolvable)
    def pct(k):
        return sizes[min(int(len(sizes) * k), len(sizes) - 1)] if sizes else 0

    return {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "census": census_path.name, "removals": removals_path.name,
            "method": ("adjudication of unresolvable declared parents by "
                       "platform-independent signals; phantom evidence vetoes "
                       "existence evidence"),
        },
        "population": {
            "probed": probed,
            "unresolvable": n,
            "unresolvable_rate": n / probed if probed else 0.0,
        },
        "verdicts": {
            "phantom_suspected": phantom,
            "corroborated_existed": corrob,
            "undetermined": undet,
            "phantom_share": phantom / n if n else 0.0,
            "corroborated_share": corrob / n if n else 0.0,
        },
        "evidence": dict(evidence_tally),
        "adjudicated_rate": {
            # Metadata-only adjudication, SUPERSEDED for every rate the paper
            # reports by live_sample.adjudicated_disappearance_rate, which
            # re-probes each owner's live catalogue and is calibrated on a
            # control arm. Retained because the corroboration refutation needs
            # it as a subject; do not quote `upper` as the paper's ceiling.
            "superseded_by": "live_sample.adjudicated_disappearance_rate",
            # NOT a lower bound. This is what the floor would be if
            # `corroborated_existed` were sound, and name_derived_arm shows it
            # is not: the instrument carrying that class fires on half the
            # confirmed phantoms. Reported so the refutation has a subject.
            "unusable_floor_if_corroboration_held": (
                corrob / probed if probed else 0.0),
            "lower": None,
            "lower_note": "not establishable; see name_derived_arm",
            "upper": (corrob + undet) / probed if probed else 0.0,
            "unadjudicated": n / probed if probed else 0.0,
        },
        "closure": {
            "all_unresolvable": len(clos_all),
            "corroborated_only": len(clos_corrob),
            "excluding_phantom": len(clos_notphantom),
            "size_max": sizes[-1] if sizes else 0,
            "size_p50": pct(0.50), "size_p90": pct(0.90),
            "size_p99": pct(0.99),
            "share_with_closure_le_1": (
                sum(1 for s in sizes if s <= 1) / len(sizes) if sizes else 0.0),
        },
        "detail": verdicts,
    }


# ------------------------------------------------- corroboration: a failed arm


def corroboration_arm(census_path: Path, removals_path: Path,
                      confirmed_phantoms: list | None = None,
                      k: int = 2) -> dict:
    """Test --- and reject --- independent corroboration as a phantom signal.

    The tempting second instrument: a phantom is an idiosyncratic string one
    uploader wrote down, two accounts do not independently invent the same one,
    so the rate at which a parent is named by >= k *distinct* accounts should be
    near zero for phantoms and positive for repositories that existed. The
    deficit between unresolvable and surviving parents would then cap the
    phantom share and give the lower bound the live arm cannot supply.

    It does not work, and the live arm is what refutes it: the phantoms we
    confirm are overwhelmingly corroborated. They are family shorthands for
    well-known models, and independent uploaders converge on the same
    abbreviation precisely because the family is well known. Corroboration
    measures fame, not existence. We keep the computation, and the refutation,
    because a reader will think of this instrument and deserves to know it was
    tried and why it fails.
    """
    census = json.loads(census_path.read_text())
    rem = json.loads(removals_path.read_text())
    state = {r["id"]: r["state"] for r in rem["results"]}

    owners_of = defaultdict(set)
    for r in census["rows"]:
        co = _split(r["model_id"])[0]
        for p in r["declared_parents"]:
            p = str(p).strip()
            if p.count("/") == 1:
                owners_of[p].add(co)

    def rate(pool):
        n = len(pool)
        c = sum(1 for p in pool if len(owners_of[p]) >= k)
        lo, hi = _wilson(c, n)
        return {"n": n, "corroborated": c,
                "rate": c / n if n else 0.0, "ci95": [lo, hi]}

    unres = [p for p in owners_of if state.get(p) == "restricted"]
    survive = [p for p in owners_of if state.get(p) == "present"]
    u, s = rate(unres), rate(survive)

    ph = rate([p for p in (confirmed_phantoms or []) if p in owners_of])
    # The assumption the instrument needs is that this is ~0. If confirmed
    # phantoms are corroborated at or above the population rate, the deficit
    # cannot be attributed to phantoms and no bound follows from it.
    refuted = bool(ph["n"]) and ph["rate"] >= u["rate"]

    return {
        "k_distinct_owners": k,
        "unresolvable": u,
        "surviving_probed": s,
        "confirmed_phantoms": ph,
        "deficit": s["rate"] - u["rate"],
        "assumption": "phantoms are corroborated by >=k distinct accounts "
                      "at a rate near zero",
        "assumption_refuted": refuted,
        "conclusion": (
            "refuted: confirmed phantoms are corroborated at "
            f"{ph['rate']*100:.0f}% against {u['rate']*100:.1f}% for the "
            "unresolvable population, so corroboration tracks fame rather than "
            "existence and the deficit yields no bound on the phantom share"
            if refuted else
            "not refuted on the confirmed phantoms available"),
    }


def name_derived_arm(census_path: Path, removals_path: Path,
                     confirmed_phantoms: list | None = None) -> dict:
    """Test --- and reject --- the instrument the lower bound rests on.

    `corroborated_existed` is the only class that could put a floor under the
    disappearance rate, and \\emph{name_derived} carries almost all of it: a
    child whose identifier mechanically contains the parent's name looks like a
    third party attesting that the parent was a real thing they built on.

    The live arm refutes it twice over. It fires on the great majority of the
    whole unresolvable population, so it barely discriminates at all; and it
    fires on half the parents the live arm \\emph{confirms} are phantoms,
    including the one carrying the largest surviving closure. That is the
    expected failure once stated plainly: a shorthand for a famous family is
    exactly the string derivative names are built from, so the signal fires
    hardest where the phantom risk is highest.

    We keep the computation and the refutation because the alternative is to
    delete an inconvenient instrument and report a floor we cannot defend.
    """
    rem = json.loads(removals_path.read_text())
    children = rem["orphan_children"]
    state = {r["id"]: r["state"] for r in rem["results"]}

    def fires(p: str) -> bool:
        return any(name_derived(p, c) for c in children.get(p, []))

    def rate(pool):
        n = len(pool)
        c = sum(1 for p in pool if fires(p))
        lo, hi = _wilson(c, n)
        return {"n": n, "fires": c, "rate": c / n if n else 0.0,
                "ci95": [lo, hi]}

    unres = [p for p, s in state.items() if s == "restricted"]
    u = rate(unres)
    ph = rate([p for p in (confirmed_phantoms or []) if p in state])

    # How much of the corroborated class has nothing else holding it up.
    owners_of = defaultdict(set)
    census = json.loads(census_path.read_text())
    for r in census["rows"]:
        co = _split(r["model_id"])[0]
        for p in r["declared_parents"]:
            p = str(p).strip()
            if p.count("/") == 1:
                owners_of[p].add(co)
    only_nd = sum(1 for p in unres if fires(p) and len(owners_of[p]) < 2)
    klass = sum(1 for p in unres if fires(p) or len(owners_of[p]) >= 2)

    refuted = bool(ph["n"]) and ph["rate"] > 0.0

    return {
        "population": u,
        "confirmed_phantoms": ph,
        "corroborated_class": klass,
        "resting_on_name_derived_alone": only_nd,
        "share_of_class": only_nd / klass if klass else 0.0,
        "assumption": "a name-derived child attests the parent existed, so it "
                      "does not fire on phantoms",
        "assumption_refuted": refuted,
        "conclusion": (
            f"refuted: fires on {ph['fires']}/{ph['n']} confirmed phantoms and "
            f"on {u['rate']*100:.1f}% of the unresolvable population, so it "
            "neither discriminates nor excludes phantoms; the lower bound it "
            "would license is not reported"
            if refuted else
            "not refuted on the confirmed phantoms available"),
    }


def agreement_arm(report: dict) -> dict:
    """Head-to-head between the two phantom detectors in this report.

    They run the same affix rule against different catalogues: the offline arm
    intersects with the census snapshot, the live arm with a catalogue query
    issued at validation time. That makes them separate instruments with
    separate error modes, and leaving both counts in the artifact without
    saying which one the headline follows invites exactly the question of which
    number is real.

    The rule is that only the live arm *confirms*. It is the one with a control
    arm and therefore the only one with a measured false-positive rate; the
    offline arm has none and its firing is a suspicion. This block measures how
    far that distinction actually moves anything, on the parents both arms
    cover and on the closure.
    """
    off = {k for k, v in report["detail"].items()
           if v["verdict"] == "phantom_suspected"}
    ls = report.get("live_sample")
    if not ls:
        return {"available": False}
    det = ls["detail"]
    sampled = {k for k, v in det.items() if v.get("arm") in ("head", "tail")}
    overlap = sorted(off & sampled)
    agree = [k for k in overlap if det[k]["verdict"] == "phantom_suspected"]
    disagree = [k for k in overlap if det[k]["verdict"] != "phantom_suspected"]
    lo, hi = _wilson(len(agree), len(overlap))

    # Why they disagree, which is not noise: the offline arm matched a variant
    # recorded in the census, and the live catalogue now returns no same-owner
    # match at all for that needle. The evidence for "this was never a
    # repository" is itself perishable, which is this paper's own phenomenon
    # one level up.
    variant_gone = [k for k in disagree
                    if det[k].get("n_owner_models_matching") == 0]

    a = ls["closure"]["excluding_confirmed_phantom"]
    b = report["closure"]["excluding_phantom"]
    return {
        "available": True,
        "offline_suspected": len(off),
        "live_confirmed": len(sampled & off & set(agree)),
        "both_arms_cover": len(overlap),
        "agree": len(agree),
        "disagree": len(disagree),
        "offline_precision": (len(agree) / len(overlap)) if overlap else 0.0,
        "offline_precision_ci95": [lo, hi],
        "disagree_because_variant_now_absent": len(variant_gone),
        "disagreeing_ids": disagree,
        "closure_excluding_confirmed": a,
        "closure_excluding_suspected": b,
        "closure_spread": a - b,
        "closure_spread_share": (a - b) / a if a else 0.0,
        "rule": "the headline excludes confirmed phantoms only; the suspected "
                "set is reported as the sensitivity endpoint",
    }


# ------------------------------------------------------------------ live pass


UA = "usenix-sec27-retraction-study (academic measurement; read-only)"


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    import math
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


class Hub:
    """Serial, rate-limited, read-only client. Counts every request issued."""

    def __init__(self, delay: float = 0.8):
        self.delay = delay
        self.requests = 0
        self.errors = 0
        self._last = 0.0

    def _get(self, url: str):
        import urllib.error
        import urllib.request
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
        import urllib.parse
        return self._get("https://huggingface.co/api/models/"
                         + urllib.parse.quote(mid, safe="/"))

    def owner_catalogue(self, owner: str, needle: str, limit: int = 100):
        import urllib.parse
        q = urllib.parse.urlencode({"author": owner, "search": needle,
                                    "limit": limit})
        code, body = self._get("https://huggingface.co/api/models?" + q)
        ids = [m["id"] for m in body] if isinstance(body, list) else []
        return code, ids, len(ids) >= limit

    def owner_listing(self, owner: str):
        """(code, n) for the author-filtered listing.

        Returns the status code rather than collapsing to a boolean. The earlier
        version returned bool(body), which made an HTTP error, a transport
        failure and a genuinely empty catalogue the same answer -- the exact
        conflation this paper is about, committed inside its own instrument.
        The author filter is also case-sensitive while repository paths are not,
        so an empty listing does not establish that the owner is absent.
        """
        import urllib.parse
        q = urllib.parse.urlencode({"author": owner, "limit": 1})
        code, body = self._get("https://huggingface.co/api/models?" + q)
        return code, (len(body) if isinstance(body, list) else None)


def live_verdict(hub: Hub, mid: str, control: bool = False) -> dict:
    """Ask the owner's live catalogue whether `mid` is a shorthand.

    Returns one of: resolves (the name is live now), phantom_suspected (a live
    same-owner model differs by one official affix, or by case alone),
    owner_unlisted (the author-filtered listing is empty -- which is weaker than
    the owner being gone, see below), no_live_variant (the owner is listed and
    publishes no one-affix neighbour -- what a genuine removal looks like).

    Only phantom_suspected feeds the ceiling. The other three are diagnostic and
    no headline number depends on which of them fires, which matters because
    owner_unlisted turned out not to mean what its earlier name (owner_absent)
    claimed: the control arm fires it on parents that demonstrably resolve,
    because the author filter is case-sensitive where repository paths are not
    and because it does not follow a repository that moved owner.

    A 200 whose returned id differs from the requested one is a move the
    platform tracked, so it is recorded rather than silently accepted --
    rename_arm.py measures how often that happens.

    Control parents resolve by construction, so the short-circuit is bypassed
    for them and the discriminator is evaluated anyway. Without that the
    control arm would only confirm that resolving names resolve and would
    measure no specificity at all. `official_variants` excludes `mid` itself,
    so a control parent cannot match on its own name.
    """
    owner, name = _split(mid)
    code, body = hub.model(mid)
    returned = body.get("id") if isinstance(body, dict) else None
    redirected = bool(returned) and returned != mid
    if code == 200 and not control:
        return {"verdict": "resolves", "probe_code": code, "matches": [],
                "returned_id": returned if redirected else None}

    _, ids, truncated = hub.owner_catalogue(owner, name)
    neigh = official_variants(mid)
    hits = [i for i in ids if i in neigh]
    case = [i for i in ids if i.lower() == mid.lower() and i != mid]

    listing_code = listing_n = None
    if hits or case:
        v = "phantom_suspected"
    else:
        listing_code, listing_n = hub.owner_listing(owner)
        v = "owner_unlisted" if not ids and not listing_n else "no_live_variant"
    return {"verdict": v, "probe_code": code, "matches": (hits + case)[:4],
            "n_owner_models_matching": len(ids), "truncated": truncated,
            "returned_id": returned if redirected else None,
            "owner_listing_code": listing_code, "owner_listing_n": listing_n}


def _closure_index(census_path: Path):
    census = json.loads(census_path.read_text())
    kids = defaultdict(list)
    downloads = {}
    for row in census["rows"]:
        downloads[row["model_id"]] = row["downloads"]
        for p in row["declared_parents"]:
            p = str(p).strip()
            if p.count("/") == 1:
                kids[p].append(row["model_id"])

    def closure(roots):
        from collections import deque
        seen, q = set(), deque(roots)
        while q:
            cur = q.popleft()
            for ch in kids.get(cur, ()):
                if ch not in seen:
                    seen.add(ch)
                    q.append(ch)
        return seen

    def profile(roots) -> dict:
        """Everything the paper quotes about a closure, over one population.

        The escape figures must all be derived from the same root set. Quoting
        a count from the adjudicated population beside a download total or a
        largest-closure from the unadjudicated one silently mixes two
        populations, which is the error this function exists to make impossible.
        """
        from collections import deque
        roots = list(roots)
        depth, q = {}, deque((r, 0) for r in roots)
        while q:
            cur, d = q.popleft()
            for ch in kids.get(cur, ()):
                if ch not in depth or depth[ch] > d + 1:
                    depth[ch] = d + 1
                    q.append((ch, d + 1))
        hist = defaultdict(int)
        for d in depth.values():
            hist[d] += 1
        per_root = sorted(((r, len(closure([r]))) for r in roots),
                          key=lambda kv: -kv[1])
        total_dl = sum(downloads.values()) or 1
        dl = sum(downloads.get(m, 0) for m in depth)
        # Who owns the escape. A closure concentrated in one account is a
        # different finding from the same count spread across the ecosystem:
        # the count then measures one uploader's republishing behaviour, and a
        # reader is entitled to the figure with that account removed.
        owners = defaultdict(int)
        for m in depth:
            owners[m.split("/", 1)[0]] += 1
        ranked = sorted(owners.items(), key=lambda kv: -kv[1])
        return {
            "roots": len(roots),
            "closure": len(depth),
            "downloads": dl,
            "download_share": dl / total_dl,
            "deep": sum(n for d, n in hist.items() if d >= 2),
            "depth_histogram": dict(sorted(hist.items())),
            "max_closure": per_root[0] if per_root else None,
            "top": per_root[:10],
            "owners": len(owners),
            "top_owner": ranked[0][0] if ranked else None,
            "top_owner_models": ranked[0][1] if ranked else 0,
            "top_owner_share": (ranked[0][1] / len(depth)) if depth else 0.0,
            "excluding_top_owner": len(depth) - (ranked[0][1] if ranked else 0),
            "top_owners": ranked[:5],
        }

    closure.profile = profile
    return closure


def live_stratified(census_path: Path, removals_path: Path, head_k: int,
                    tail_n: int, ctrl_n: int, seed: int, delay: float,
                    checkpoint: Path) -> dict:
    """Stratified live adjudication of the unresolvable-parent population.

    Phantom names are concentrated among heavily-referenced organisation
    names, while the population is dominated by long-tail individual
    uploaders, so a uniform sample would under-sample exactly the stratum that
    carries the closure. The head -- the head_k parents with the largest
    derivative closure -- is therefore adjudicated exhaustively, and the tail
    is sampled. The control arm is drawn from parents that resolved: each one
    exists, so any veto it fires is a false positive by construction, which
    turns the discriminator's specificity into a measurement.
    """
    import random

    rem = json.loads(removals_path.read_text())
    unres = [r["id"] for r in rem["results"] if r["state"] == "restricted"]
    present = [r["id"] for r in rem["results"] if r["state"] == "present"]
    probed = rem["totals"]["probed"]

    closure = _closure_index(census_path)
    sizes = {p: len(closure([p])) for p in unres}
    ranked = sorted(unres, key=lambda p: (-sizes[p], p))
    head, tail_pool = ranked[:head_k], ranked[head_k:]

    rng = random.Random(seed)
    tail = rng.sample(tail_pool, min(tail_n, len(tail_pool)))
    ctrl = rng.sample(present, min(ctrl_n, len(present)))

    hub = Hub(delay)
    started = time.time()
    detail: dict = {}

    def run(ids, label):
        tally = defaultdict(int)
        for i, mid in enumerate(ids, 1):
            v = live_verdict(hub, mid, control=(label == "control"))
            v["arm"] = label
            v["closure"] = sizes.get(mid)
            detail[mid] = v
            tally[v["verdict"]] += 1
            if i % 25 == 0 or i == len(ids):
                print(f"  {label} {i}/{len(ids)} "
                      f"({hub.requests} req, {time.time()-started:.0f}s) "
                      + json.dumps(dict(tally)), file=sys.stderr, flush=True)
                checkpoint.write_text(json.dumps(detail, indent=1))
        return dict(tally)

    print(f"head arm (exhaustive): {len(head)}", file=sys.stderr)
    head_tally = run(head, "head")
    print(f"tail arm (sampled from {len(tail_pool)}): {len(tail)}",
          file=sys.stderr)
    tail_tally = run(tail, "tail")
    print(f"control arm: {len(ctrl)}", file=sys.stderr)
    ctrl_tally = run(ctrl, "control")

    return _aggregate(detail, unres, probed, len(tail_pool), closure,
                      {"seed": seed, "delay_s": delay, "head_k": len(head),
                       "tail_sampled": len(tail), "tail_pool": len(tail_pool),
                       "control_n": len(ctrl), "requests_issued": hub.requests,
                       "transport_errors": hub.errors,
                       "wall_clock_s": round(time.time() - started, 1),
                       "collected_utc": datetime.now(timezone.utc).isoformat(),
                       "description": (
                           "per parent: re-probe, then query the same owner's "
                           "live catalogue; the veto fires when a live "
                           "same-owner model differs from the probed name by "
                           "one official release affix or by case alone")},
                      {"head": head_tally, "tail": tail_tally,
                       "control": ctrl_tally})


def _corrected(observed: float, fpr: float) -> float:
    """Observed discriminator firing rate, corrected for its false positives.

    The control arm measures how often the veto fires on parents that are known
    to exist. Left uncorrected, that rate inflates the phantom share and so
    deflates the disappearance ceiling --- the direction that flatters us.
    Sensitivity is unmeasurable here, because we have no ground-truth phantoms
    to miss; assuming it is perfect yields the smallest phantom share
    consistent with the observation, hence the largest ceiling. We would rather
    overstate the ceiling than understate it.
    """
    if fpr >= 1.0:
        return 0.0
    return max(0.0, min(1.0, (observed - fpr) / (1.0 - fpr)))


def _aggregate(detail: dict, unres: list, probed: int, n_tail_pool: int,
               closure, protocol: dict, tallies: dict) -> dict:
    """Derive the report from per-parent verdicts. Pure: no network."""
    def arm(a):
        return [m for m, v in detail.items() if v.get("arm") == a]

    def phantoms(a):
        return [m for m in arm(a)
                if detail[m]["verdict"] == "phantom_suspected"]

    head, tail, ctrl = arm("head"), arm("tail"), arm("control")
    hp, tp, fp = phantoms("head"), phantoms("tail"), len(phantoms("control"))
    t_lo, t_hi = _wilson(len(tp), len(tail))
    f_lo, f_hi = _wilson(fp, len(ctrl))
    fpr = fp / len(ctrl) if ctrl else 0.0

    raw_head = len(hp) / len(head) if head else 0.0
    raw_tail = len(tp) / len(tail) if tail else 0.0

    # Head is exhaustive over its stratum, so its only uncertainty is the
    # discriminator's; the tail carries sampling uncertainty as well. Each
    # bound pairs the observation with the opposing false-positive bound.
    est_pt = (_corrected(raw_head, fpr) * len(head)
              + _corrected(raw_tail, fpr) * n_tail_pool)
    est_lo = (_corrected(raw_head, f_hi) * len(head)
              + _corrected(t_lo, f_hi) * n_tail_pool)
    est_hi = (_corrected(raw_head, f_lo) * len(head)
              + _corrected(t_hi, f_lo) * n_tail_pool)

    n_unres = len(unres)
    base = n_unres / probed if probed else 0.0
    confirmed = hp + tp
    share = (lambda x: x / n_unres if n_unres else 0.0)

    return {
        "protocol": protocol,
        "head_arm": {"n": len(head), "tally": tallies.get("head", {}),
                     "phantom": len(hp), "phantom_rate_raw": raw_head,
                     "phantom_rate_corrected": _corrected(raw_head, fpr),
                     "phantom_ids": hp[:40]},
        "tail_arm": {"n": len(tail), "tally": tallies.get("tail", {}),
                     "phantom": len(tp), "phantom_rate_raw": raw_tail,
                     "phantom_rate_corrected": _corrected(raw_tail, fpr),
                     "phantom_ci95": [t_lo, t_hi], "phantom_ids": tp[:40]},
        "control_arm": {"n": len(ctrl), "tally": tallies.get("control", {}),
                        "false_positive": fp, "false_positive_rate": fpr,
                        "false_positive_ci95": [f_lo, f_hi],
                        "note": ("every parent here resolves, so any veto is a "
                                 "false positive by construction")},
        "population_estimate": {
            "unresolvable": n_unres,
            "phantom_point": est_pt,
            "phantom_ci95": [est_lo, est_hi],
            "phantom_share_point": share(est_pt),
            "phantom_share_ci95": [share(est_lo), share(est_hi)],
            "phantom_share_uncorrected": share(
                len(hp) + raw_tail * n_tail_pool),
            "correction": ("firing rates are corrected for the control arm's "
                           "measured false positive rate assuming perfect "
                           "sensitivity, which is the assumption that yields "
                           "the largest disappearance ceiling"),
        },
        "adjudicated_disappearance_rate": {
            "unadjudicated": base,
            "point": base * (1 - share(est_pt)),
            "lower": base * (1 - share(est_hi)),
            "upper": base * (1 - share(est_lo)),
        },
        "closure": {
            "all_unresolvable": len(closure(unres)),
            "excluding_confirmed_phantom": len(
                closure([p for p in unres if p not in set(confirmed)])),
            "confirmed_phantom_parents": len(confirmed),
            # Every escape figure the paper quotes, computed over each
            # population separately so the two can never be mixed in prose.
            "profile_all": closure.profile(unres),
            "profile_adjudicated": closure.profile(
                [p for p in unres if p not in set(confirmed)]),
            "note": ("exact over the adjudicated set; the unadjudicated tail "
                     "is not extrapolated because closures overlap"),
        },
        "detail": detail,
    }


def _requests_log(detail_path: Path) -> Path:
    return detail_path.with_suffix(".requests.jsonl")


def _log_requests(detail_path: Path, phase: str, n: int, errors: int) -> None:
    """Append a collection phase's request count.

    The ethics appendix sums actual request totals rather than recalling them,
    and this measurement was collected in more than one phase, so the total has
    to be accumulated rather than read off the last one.
    """
    rec = {"phase": phase, "requests": n, "transport_errors": errors,
           "utc": datetime.now(timezone.utc).isoformat()}
    with _requests_log(detail_path).open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


def redo_control(census_path: Path, removals_path: Path, detail_path: Path,
                 seed: int, delay: float) -> None:
    """Re-probe only the control arm and merge it into saved verdicts.

    The control arm is the only one whose verdicts depend on the
    discriminator's control path. The head and tail arms adjudicate names that
    answer 401, which never reached that path, so re-probing them would load
    the hub without changing a single verdict. The original draw order is
    replayed so the control set is the same one.
    """
    detail = json.loads(detail_path.read_text())
    rem = json.loads(removals_path.read_text())
    unres = [r["id"] for r in rem["results"] if r["state"] == "restricted"]
    present = [r["id"] for r in rem["results"] if r["state"] == "present"]
    n = {a: sum(1 for v in detail.values() if v.get("arm") == a)
         for a in ("head", "tail", "control")}

    closure = _closure_index(census_path)
    sizes = {p: len(closure([p])) for p in unres}
    tail_pool = sorted(unres, key=lambda p: (-sizes[p], p))[n["head"]:]

    rng = random.Random(seed)
    rng.sample(tail_pool, min(n["tail"], len(tail_pool)))   # replay draw order
    ctrl = rng.sample(present, min(n["control"], len(present)))

    hub = Hub(delay)
    started = time.time()
    tally: dict = defaultdict(int)
    print(f"control arm redo: {len(ctrl)}", file=sys.stderr)
    for i, mid in enumerate(ctrl, 1):
        v = live_verdict(hub, mid, control=True)
        v["arm"] = "control"
        detail[mid] = v
        tally[v["verdict"]] += 1
        if i % 25 == 0 or i == len(ctrl):
            print(f"  control {i}/{len(ctrl)} ({hub.requests} req, "
                  f"{time.time()-started:.0f}s) " + json.dumps(dict(tally)),
                  file=sys.stderr, flush=True)
            detail_path.write_text(json.dumps(detail, indent=1))
    _log_requests(detail_path, "control_redo", hub.requests, hub.errors)


def recompute(census_path: Path, removals_path: Path, detail_path: Path,
              seed: int, delay: float) -> dict:
    """Re-derive the stratified report from saved verdicts, issuing no requests.

    The aggregation is a pure function of the per-parent verdicts, so a change
    to how the arms are combined does not require re-probing the hub.
    """
    from collections import Counter
    detail = json.loads(detail_path.read_text())
    rem = json.loads(removals_path.read_text())
    unres = [r["id"] for r in rem["results"] if r["state"] == "restricted"]
    probed = rem["totals"]["probed"]
    n_head = sum(1 for v in detail.values() if v.get("arm") == "head")
    tallies = {a: dict(Counter(v["verdict"] for v in detail.values()
                               if v.get("arm") == a))
               for a in ("head", "tail", "control")}
    closure = _closure_index(census_path)
    sizes = {p: len(closure([p])) for p in unres}
    n_tail_pool = len(sorted(unres, key=lambda p: (-sizes[p], p))[n_head:])
    log = _requests_log(detail_path)
    phases = [json.loads(l) for l in log.read_text().splitlines()
              if l.strip()] if log.exists() else []
    return _aggregate(
        detail, unres, probed, n_tail_pool, closure,
        {"seed": seed, "delay_s": delay, "head_k": n_head,
         "tail_sampled": sum(1 for v in detail.values()
                             if v.get("arm") == "tail"),
         "tail_pool": n_tail_pool,
         "control_n": sum(1 for v in detail.values()
                          if v.get("arm") == "control"),
         "requests_issued": sum(p["requests"] for p in phases),
         "transport_errors": sum(p["transport_errors"] for p in phases),
         "collection_phases": phases,
         "recomputed_from": str(detail_path),
         "description": (
             "per parent: re-probe, then query the same owner's live "
             "catalogue; the veto fires when a live same-owner model differs "
             "from the probed name by one official release affix or by case "
             "alone")},
        tallies)


def live_checks(delay: float = 1.0) -> dict:
    """The two instrument checks the measurement depends on, recorded.

    Both were previously asserted in prose and never run: that the platform
    answers 401 for a repository that never existed, and that a gated model
    answers 200 rather than 401 (so gating does not explain the 401 set).
    """
    import urllib.error
    import urllib.request

    UA = "usenix-sec27-retraction-study (academic measurement; read-only)"

    def probe(mid):
        req = urllib.request.Request(
            "https://huggingface.co/api/models/" + mid,
            headers={"User-Agent": UA})
        try:
            r = urllib.request.urlopen(req, timeout=20)
            body = json.loads(r.read())
            return {"code": r.status, "gated": body.get("gated")}
        except urllib.error.HTTPError as e:
            return {"code": e.code, "gated": None}
        except Exception as e:
            return {"code": type(e).__name__, "gated": None}

    cases = [
        ("nonexistent_control",
         "usenix-sec27-retraction-study/repository-that-never-existed-a9f3e1"),
        # The owner above does not exist either, so its 401 could mean "unknown
        # owner" rather than "unknown repository". This second control holds the
        # owner live and varies only the repository name, which is the
        # comparison the indistinguishability claim actually rests on.
        ("nonexistent_under_live_owner",
         "meta-llama/repository-that-never-existed-a9f3e1"),
        ("gated_control", "meta-llama/Llama-2-7b-hf"),
        ("public_control", "bert-base-uncased"),
    ]
    out = {}
    for label, mid in cases:
        out[label] = {"id": mid, **probe(mid)}
        time.sleep(delay)
    out["interpretation"] = {
        "nonexistent_answers_401": out["nonexistent_control"]["code"] == 401,
        "gated_answers_200": out["gated_control"]["code"] == 200,
        "gating_explains_401": False if out["gated_control"]["code"] == 200
                               else None,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    ap.add_argument("--removals", type=Path,
                    default=RESULTS / "removals_full.json")
    ap.add_argument("--out", type=Path, default=RESULTS / "validation.json")
    ap.add_argument("--live", action="store_true",
                    help="also run the three instrument controls (3 requests)")
    ap.add_argument("--live-sample", type=int, default=0, metavar="N",
                    help="tail-stratum sample size (0 disables the live pass)")
    ap.add_argument("--head", type=int, default=200,
                    help="head stratum: parents with the largest closure")
    ap.add_argument("--control", type=int, default=300,
                    help="control-arm size (parents known to resolve)")
    ap.add_argument("--seed", type=int, default=20260817)
    ap.add_argument("--delay", type=float, default=0.8)
    ap.add_argument("--recompute", type=Path, metavar="DETAIL",
                    help="re-derive the report from saved per-parent verdicts "
                         "instead of probing; issues no requests")
    ap.add_argument("--redo-control", action="store_true",
                    help="with --recompute: re-probe the control arm first "
                         "and merge it into the saved verdicts")
    ap.add_argument("--force", action="store_true",
                    help="allow an offline-only run to overwrite a report "
                         "that already carries the stratified live arm")
    a = ap.parse_args()

    rep = adjudicate(a.census, a.removals)
    if a.live:
        print("running live instrument controls (3 requests)...",
              file=sys.stderr)
        rep["instrument_controls"] = live_checks()
    if a.recompute:
        if a.redo_control:
            redo_control(a.census, a.removals, a.recompute, a.seed, a.delay)
        rep["live_sample"] = recompute(a.census, a.removals, a.recompute,
                                       a.seed, a.delay)
    elif a.live_sample:
        rep["live_sample"] = live_stratified(
            a.census, a.removals, a.head, a.live_sample, a.control,
            a.seed, a.delay, a.out.with_suffix(".partial.json"))

    # Control-arm vetoes are false positives against repositories known to
    # exist, not confirmed phantoms, so they must not enter this list.
    confirmed = [m for m, d in rep.get("live_sample", {})
                 .get("detail", {}).items()
                 if d.get("verdict") == "phantom_suspected"
                 and d.get("arm") in ("head", "tail")]
    rep["corroboration_arm"] = corroboration_arm(a.census, a.removals,
                                                 confirmed)
    rep["name_derived_arm"] = name_derived_arm(a.census, a.removals, confirmed)
    rep["agreement_arm"] = agreement_arm(rep)

    # A bare run computes only the offline arm. Letting it overwrite a report
    # that carries the stratified arm would silently delete the live-probed
    # verdicts -- and leave behind a file that still looks complete, which is
    # worse than failing. Refuse instead, and name the offline recovery.
    if a.out.exists() and "live_sample" not in rep and not a.force:
        prior = json.loads(a.out.read_text())
        if "live_sample" in prior:
            sys.exit(
                f"refusing to overwrite {a.out.name}: it holds a live_sample "
                f"arm this run did not recompute.\n"
                f"  to re-derive it offline (no requests):\n"
                f"    validate_probe.py --recompute "
                f"{a.out.with_suffix('.partial.json').name} --live\n"
                f"  to discard it anyway: --force")

    a.out.write_text(json.dumps(rep, indent=1))

    v, r, c = rep["verdicts"], rep["adjudicated_rate"], rep["closure"]
    n = rep["population"]["unresolvable"]
    print(f"unresolvable declared parents: {n:,} "
          f"of {rep['population']['probed']:,} probed "
          f"({rep['population']['unresolvable_rate']*100:.1f}%)")
    print(f"  phantom suspected     {v['phantom_suspected']:>6,} "
          f"({v['phantom_share']*100:4.1f}%)")
    print(f"  corroborated existed  {v['corroborated_existed']:>6,} "
          f"({v['corroborated_share']*100:4.1f}%)")
    print(f"  undetermined          {v['undetermined']:>6,}")
    print(f"adjudicated disappearance rate: at most "
          f"{r['upper']*100:.1f}% "
          f"(unadjudicated {r['unadjudicated']*100:.1f}%); "
          f"no lower bound")
    print(f"closure: all {c['all_unresolvable']:,} / "
          f"excl. phantom {c['excluding_phantom']:,} / "
          f"corroborated {c['corroborated_only']:,}")
    print(f"closure size max {c['size_max']:,}, p99 {c['size_p99']}, "
          f"p90 {c['size_p90']}, median {c['size_p50']}; "
          f"{c['share_with_closure_le_1']*100:.0f}% have <=1")
    ca = rep["corroboration_arm"]
    print(f"corroboration test (>= {ca['k_distinct_owners']} distinct declaring "
          f"accounts):")
    print(f"  surviving probed parents {ca['surviving_probed']['rate']*100:5.2f}%"
          f"  (n={ca['surviving_probed']['n']:,})")
    print(f"  unresolvable parents     {ca['unresolvable']['rate']*100:5.2f}%"
          f"  (n={ca['unresolvable']['n']:,})")
    print(f"  confirmed phantoms       {ca['confirmed_phantoms']['rate']*100:5.2f}%"
          f"  (n={ca['confirmed_phantoms']['n']:,})")
    print(f"  {ca['conclusion']}")
    nd = rep["name_derived_arm"]
    print("name-derived test (the instrument the floor would rest on):")
    print(f"  unresolvable population  {nd['population']['rate']*100:5.2f}%"
          f"  (n={nd['population']['n']:,})")
    print(f"  confirmed phantoms       {nd['confirmed_phantoms']['rate']*100:5.2f}%"
          f"  (n={nd['confirmed_phantoms']['n']:,})")
    print(f"  {nd['share_of_class']*100:.0f}% of the corroborated class rests "
          f"on it alone ({nd['resting_on_name_derived_alone']:,} parents)")
    print(f"  {nd['conclusion']}")
    if "instrument_controls" in rep:
        print("controls:", json.dumps(rep["instrument_controls"]
                                      ["interpretation"]))
    if "live_sample" in rep:
        ls = rep["live_sample"]
        h, t, ct = ls["head_arm"], ls["tail_arm"], ls["control_arm"]
        pe, ad, cl = (ls["population_estimate"],
                      ls["adjudicated_disappearance_rate"], ls["closure"])
        print(f"\nlive stratified adjudication "
              f"({ls['protocol']['requests_issued']:,} requests, "
              f"{ls['protocol'].get('wall_clock_s', 0)/60:.0f} min)")
        print(f"  head  n={h['n']:<4} phantom {h['phantom']:<4} "
              f"(raw {h['phantom_rate_raw']*100:.1f}% -> corrected "
              f"{h['phantom_rate_corrected']*100:.1f}%) "
              + json.dumps(h["tally"]))
        print(f"  tail  n={t['n']:<4} phantom {t['phantom']:<4} "
              f"(raw {t['phantom_rate_raw']*100:.1f}% "
              f"[{t['phantom_ci95'][0]*100:.1f},{t['phantom_ci95'][1]*100:.1f}]"
              f" -> corrected {t['phantom_rate_corrected']*100:.1f}%) "
              + json.dumps(t["tally"]))
        print(f"  ctrl  n={ct['n']:<4} false pos {ct['false_positive']} "
              f"({ct['false_positive_rate']*100:.1f}% "
              f"[{ct['false_positive_ci95'][0]*100:.1f},"
              f"{ct['false_positive_ci95'][1]*100:.1f}])")
        print(f"  phantom share of the 401 population: "
              f"{pe['phantom_share_point']*100:.1f}% "
              f"[{pe['phantom_share_ci95'][0]*100:.1f},"
              f"{pe['phantom_share_ci95'][1]*100:.1f}] "
              f"(uncorrected {pe['phantom_share_uncorrected']*100:.1f}%)")
        print(f"  adjudicated disappearance {ad['lower']*100:.1f}%--"
              f"{ad['upper']*100:.1f}% (point {ad['point']*100:.1f}%, "
              f"unadjudicated {ad['unadjudicated']*100:.1f}%)")
        print(f"  escaped closure {cl['all_unresolvable']:,} -> "
              f"{cl['excluding_confirmed_phantom']:,} excluding "
              f"{cl['confirmed_phantom_parents']} confirmed phantom parents")


if __name__ == "__main__":
    main()
