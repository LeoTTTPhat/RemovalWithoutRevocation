"""What a real removal leaves behind, and what Revoke would reach.

Three things the previous draft could not do, now done against real data:

  1. the real declared derivation graph from the census, rather than a synthetic
     one, and the closure of artifacts that have actually been removed
  2. how many derivatives of a removed artifact are still present and still
     being downloaded --- the "what escapes" number the paper was missing
  3. Revoke as built, driven over that real graph: what a root-anchored
     revocation reaches that a single-artifact removal does not, and what the
     enforcement check costs
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import subprocess
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import baselines
from revoke import (
    GraphSnapshot, Issuer, MerkleLog, RemovalStatement, RevocationClient,
)

RESULTS = Path(__file__).parent.parent / "eval" / "results"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def build_graph(census: dict):
    """child -> parents, on the same edge set the reported graph is built from.

    The filter is `revoke_eval.build_graph`'s, and it has to stay that way: a
    card naming one parent twice declares one relation, and a placeholder
    occupies the field without naming anything. Admitting either would widen
    this graph past the one the paper reports edges for, and every number below
    is computed over it.
    """
    from revoke_eval import PLACEHOLDERS
    parents, downloads, tagclass = {}, {}, {}
    for r in census["rows"]:
        mid = r["model_id"]
        downloads[mid] = r["downloads"]
        tagclass[mid] = r["tag_class"]
        seen, ps = set(), []
        for p in r["declared_parents"]:
            q = str(p).strip()
            if q.count("/") != 1 or q.lower() in PLACEHOLDERS or q in seen:
                continue
            seen.add(q)
            ps.append(q)
        if ps:
            parents[mid] = ps
    children = defaultdict(list)
    for c, ps in parents.items():
        for p in ps:
            children[p].append(c)
    return parents, dict(children), downloads, tagclass


def closure(roots, children: dict) -> set:
    """Every artifact reachable from a removed root by declared derivation."""
    seen, q = set(), deque(roots)
    while q:
        cur = q.popleft()
        for ch in children.get(cur, ()):
            if ch not in seen:
                seen.add(ch)
                q.append(ch)
    return seen


def _degrade_independent(full, omega, rng):
    """Each edge is dropped on its own coin: the easy case."""
    degraded = {}
    for c, ps in full.items():
        kept = tuple(p for p in ps if rng.random() >= omega)
        if kept:
            degraded[c] = kept
    return degraded


def _degrade_clustered(full, omega, rng):
    """Whole uploaders go silent, which is how omission actually arrives.

    An uploader who does not declare lineage does not declare it for one model
    and then declare it for the next, and the probe measures that clustering
    directly. Independent per-edge omission scatters the loss thinly across the
    graph; clustering removes connected regions of it, which is the case a
    snapshot-anchored predicate should be made to survive.
    """
    by_owner = defaultdict(list)
    for c in full:
        by_owner[c.split("/", 1)[0]].append(c)
    total = sum(len(v) for v in full.values())
    target = omega * total
    owners = list(by_owner)
    rng.shuffle(owners)

    degraded = dict(full)
    dropped = 0
    for o in owners:
        if dropped >= target:
            break
        kids = by_owner[o]
        size = sum(len(full[c]) for c in kids)
        if dropped + size <= target:
            for c in kids:
                del degraded[c]
            dropped += size
            continue
        # Owner sizes are heavy-tailed, so taking whole owners greedily
        # overshoots the budget several-fold as soon as a large one is drawn,
        # and the arm would then differ from the independent one in how much
        # was lost rather than in how it clustered. The owner that overshoots
        # is silenced only far enough to hit the budget exactly.
        rng.shuffle(kids)
        for c in kids:
            if dropped >= target:
                break
            dropped += len(full[c])
            del degraded[c]
        break
    return degraded


def retroactive_widening(vanished, parents, children, downloads, census_ids,
                         omissions=(0.1, 0.2, 0.3, 0.5), seed=20260818,
                         clustered_reps=5) -> dict:
    """Does improving the snapshot widen statements already issued? Measured.

    Section 4's architectural claim is that a statement names a root and the
    predicate reads the snapshot in force at *verification* time, so a graph
    that improves after issuance widens what those statements reach without
    anyone reissuing them. A mechanism that ships the derivative list inside
    the statement cannot do this: its enumeration is frozen at issuance, and
    recovering the same reach costs one reissued statement per root.

    So: issue against a deliberately degraded snapshot, publish the full one,
    change nothing else, and count what the same statements now refuse. Run
    twice over the same graph, degrading independently and by owner, because a
    result that holds only under independent omission would be an artefact of
    the sampling model in a paper whose own probe measures clustering.
    """
    full = {c: tuple(ps) for c, ps in parents.items()}
    ids = list(census_ids)

    def arm(omega, degraded):
        iss = Issuer("hub")
        snap_a = GraphSnapshot("degraded", degraded, 0.0)
        pa = iss.publish_snapshot(snap_a)
        pubs = [iss.publish_removal(
            RemovalStatement(p, (), "", "policy", "hub", 0.0)) for p in vanished]
        cli = RevocationClient(iss.pub_bytes())
        assert cli.refresh(iss.signed_tree_head(now=0.0), now=0.0)
        assert cli.ingest_snapshot(snap_a, pa, iss.log)
        for pub in pubs:
            assert cli.ingest_removal(pub, iss.log)
        issued = len(cli.roots)

        before = {m for m in ids if not cli.check(m, now=0.0)["allow"]}

        # The only thing that changes: a better snapshot, logged and ingested.
        # No statement is reissued, and the assertion below is what makes that
        # a measurement rather than a description of the code.
        snap_b = GraphSnapshot("full", full, 0.0)
        pb = iss.publish_snapshot(snap_b)
        assert cli.refresh(iss.signed_tree_head(now=1.0),
                           iss.log.consistency_proof(cli._sth_size,
                                                     len(iss.log)), now=1.0)
        assert cli.ingest_snapshot(snap_b, pb, iss.log)
        assert len(cli.roots) == issued

        after = {m for m in ids if not cli.check(m, now=0.0)["allow"]}
        gained = after - before
        assert not (before - after), "widening must not un-refuse anything"

        # What the comparator actually costs. A mechanism shipping its
        # derivative list inside the statement has to reissue a statement only
        # where that list changed, so charging it one per root overstates it by
        # every root whose closure the repair left alone.
        ch_deg, ch_full = defaultdict(list), defaultdict(list)
        for c, ps in degraded.items():
            for p in ps:
                ch_deg[p].append(c)
        for c, ps in full.items():
            for p in ps:
                ch_full[p].append(c)
        reissue = sum(1 for r in set(vanished)
                      if closure([r], ch_full) != closure([r], ch_deg))

        return {
            "omission": omega,
            "edges_in_degraded": sum(len(v) for v in degraded.values()),
            "edges_in_full": sum(len(v) for v in full.values()),
            "statements_issued": issued,
            "statements_reissued": 0,
            "reissue_cost": reissue,
            "refused_before": len(before),
            "refused_after": len(after),
            "gained": len(gained),
            "gained_share_of_final": len(gained) / (len(after) or 1),
            "gained_downloads": sum(downloads.get(m, 0) for m in gained),
        }

    def summarise(reps: list) -> dict:
        """Both arms are replicated and summarised identically.

        The uniform arm ran once while the clustered one ran five times, which
        made a tight single draw look like a point and a spread look like
        noise; with the same treatment the two are comparable and the overlap
        between them is visible rather than asserted away.
        """
        med = lambda k: statistics.median(r[k] for r in reps)
        shares = sorted(r["gained_share_of_final"] for r in reps)
        return {
            "omission": reps[0]["omission"],
            "replicates": len(reps),
            "realized_omission": [
                round((r["edges_in_full"] - r["edges_in_degraded"])
                      / r["edges_in_full"], 4) for r in reps],
            "edges_in_full": reps[0]["edges_in_full"],
            "statements_issued": reps[0]["statements_issued"],
            "statements_reissued": 0,
            "reissue_cost": med("reissue_cost"),
            "refused_before": med("refused_before"),
            "refused_after": med("refused_after"),
            "gained": med("gained"),
            "gained_downloads": med("gained_downloads"),
            "gained_share_of_final": statistics.median(shares),
            "gained_share_min": shares[0],
            "gained_share_max": shares[-1],
        }

    arms, clustered = [], []
    for w in omissions:
        arms.append(summarise(
            [arm(w, _degrade_independent(full, w, random.Random(seed + i)))
             for i in range(clustered_reps)]))
        clustered.append(summarise(
            [arm(w, _degrade_clustered(full, w, random.Random(seed + i)))
             for i in range(clustered_reps)]))

    # Which owner absorbs the clustered budget, since one account holds a
    # large enough share of the declared edges to exhaust it alone: the
    # replicate spread is partly that draw and should be reportable as such.
    by_owner = defaultdict(int)
    for c, ps in full.items():
        by_owner[c.split("/", 1)[0]] += len(ps)
    top, top_edges = max(by_owner.items(), key=lambda kv: kv[1])

    return {
        "arms": arms,
        "clustered_arms": clustered,
        "replicates": clustered_reps,
        "top_owner": top,
        "top_owner_edges": top_edges,
        "top_owner_edge_share": top_edges / sum(by_owner.values()),
        "clustering_note": (
            "both arms are replicated and summarised identically; the "
            "clustered arm silences whole uploaders rather than individual "
            "edges, matched on the fraction of edges lost"),
        "frozen_enumeration_gain": 0,
        "frozen_enumeration_note": (
            "a statement carrying its own derivative list gains nothing here "
            "by construction; recovering the widening costs one reissued "
            "statement per root whose derivative list changed, against the "
            "single logged snapshot Revoke publishes"),
    }


def archive_confirmed_escape(children, downloads, archive: dict) -> dict:
    """The escape count that needs no extrapolation at all.

    Everywhere else the escape figures rest on parents that merely fail to
    resolve, which pools deletion with privatisation and with names that never
    existed. These parents are different: a third-party archive holds a 200
    capture, so the repository provably served content and provably stopped.
    The closure below is therefore an exact count of models descending from a
    confirmed removal, with no rate, no correction and no inference.
    """
    conf = {k: v for k, v in archive.get("detail", {}).items()
            if v.get("arm", "").startswith("unresolvable")
            and v.get("verdict") == "archived"}
    head = [k for k, v in conf.items() if v["arm"] == "unresolvable_head"]

    def depths(roots):
        seen, q = {r: 0 for r in roots}, deque((r, 0) for r in roots)
        while q:
            cur, d = q.popleft()
            for ch in children.get(cur, ()):
                if ch not in seen or seen[ch] > d + 1:
                    seen[ch] = d + 1
                    q.append((ch, d + 1))
        return {k: v for k, v in seen.items() if v > 0}

    def arm(roots):
        cl = depths(roots)
        # Whose republishing this closure is. The headline escape count is
        # three-quarters one account, which is reported wherever it is quoted;
        # this stratum rests on external proof instead of on a rate, so
        # whether it carries the same concentration is worth stating rather
        # than leaving a reader to assume it does.
        own = Counter(m.split("/")[0] if "/" in m else "(none)" for m in cl)
        top = own.most_common(1)[0] if own else (None, 0)
        return {
            "roots": len(roots),
            "closure": len(cl),
            "deep": sum(1 for d in cl.values() if d >= 2),
            "downloads": sum(downloads.get(m, 0) for m in cl),
            "max_single": max((len(depths([r])) for r in roots), default=0),
            "owners": len(own),
            "top_owner": top[0],
            "top_owner_models": top[1],
            "top_owner_share": (top[1] / len(cl)) if cl else 0.0,
        }

    return {"head_exhaustive": arm(head), "all_archived": arm(list(conf)),
            "note": ("the head arm is exhaustive over the largest-closure "
                     "stratum, so its count is not a sample estimate")}


def instrument_disagreement(archive: dict, validation: dict) -> dict:
    """Do the ceiling's and the floor's instruments ever contradict each other?

    They are independent by construction -- one reads a third-party capture
    index, the other reads the owner's live catalogue -- so a name both call
    removed and shorthand would be a contradiction neither could absorb.
    """
    removed = {k for k, v in archive.get("detail", {}).items()
               if v.get("arm", "").startswith("unresolvable")
               and v.get("verdict") == "archived"}
    ls = validation["live_sample"]
    phantom = set(ls["head_arm"].get("phantom_ids", ())) | set(
        ls["tail_arm"].get("phantom_ids", ()))
    suspected = {k for k, v in validation.get("detail", {}).items()
                 if v.get("verdict") == "phantom_suspected"}
    return {
        "archive_confirmed_removed": len(removed),
        "live_confirmed_phantom": len(phantom),
        "contradictions_confirming_arms": sorted(removed & phantom),
        "offline_suspected": len(suspected),
        "contradictions_with_offline_arm": sorted(removed & suspected),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    # The full probe, not the pilot: a bare run must reproduce the paper.
    ap.add_argument("--removals", type=Path,
                    default=RESULTS / "removals_full.json")
    a = ap.parse_args()

    census = json.loads(a.census.read_text())
    parents, children, downloads, tagclass = build_graph(census)
    rem = json.loads(a.removals.read_text())

    # The platform returns 401 for a repository that does not exist, for one
    # that is private, and for one that was deleted -- identically. A known
    # gated model answers 200, so gating is excluded as an explanation. The
    # 401 set is therefore "not publicly resolvable", and the inability to say
    # which of those it is IS the finding.
    vanished = [r["id"] for r in rem["results"]
                if r["state"] in ("absent", "restricted")]
    restricted = [r["id"] for r in rem["results"] if r["state"] == "restricted"]

    # ---- 1. what escapes a real removal -----------------------------------
    direct = set()
    for p in vanished:
        direct.update(children.get(p, ()))
    trans = closure(vanished, children)

    esc_dl = sum(downloads.get(m, 0) for m in trans)
    total_dl = sum(downloads.values()) or 1

    depth_hist = defaultdict(int)
    # depth of each surviving descendant from its nearest removed ancestor
    seen = {}
    q = deque((p, 0) for p in vanished)
    while q:
        cur, d = q.popleft()
        for ch in children.get(cur, ()):
            if ch not in seen or seen[ch] > d + 1:
                seen[ch] = d + 1
                q.append((ch, d + 1))
    for m, d in seen.items():
        depth_hist[d] += 1

    by_class = defaultdict(int)
    for m in trans:
        by_class[tagclass.get(m, "") or "other"] += 1

    # top removals by surviving closure size
    ranked = sorted(
        ((p, len(closure([p], children))) for p in vanished),
        key=lambda kv: -kv[1])[:15]

    # ---- 2. Revoke over the real graph ------------------------------------
    # Issuer publishes the batch, then issues one head; the client accepts that
    # head and verifies every statement against it. Verifying against a root
    # shipped with the statement would prove only issuer self-consistency.
    iss = Issuer("hub")
    snap = GraphSnapshot("census-1", parents, 0.0)
    psnap = iss.publish_snapshot(snap)
    cli = RevocationClient(iss.pub_bytes())

    t0 = time.perf_counter()
    pubs = [iss.publish_removal(RemovalStatement(p, (), "", "policy", "hub",
                                                 0.0))
            for p in vanished]
    # Issuer and client share one clock. The head's timestamp is signed and the
    # client refuses a future-dated head, so signing at wall time and verifying
    # at t=0 measures a rejection rather than an ingest.
    assert cli.refresh(iss.signed_tree_head(now=0.0), now=0.0)
    assert cli.ingest_snapshot(snap, psnap, iss.log)
    for pub in pubs:
        cli.ingest_removal(pub, iss.log)
    ingest_s = time.perf_counter() - t0

    # Enforcement cost on a random sample, not the census prefix. The census is
    # download-sorted, so a prefix is the head of the distribution, where models
    # carry longer declared ancestry and the ancestor predicate walks further
    # than it does on a typical artifact.
    sample = random.Random(20260818).sample(list(downloads),
                                            min(20000, len(downloads)))
    t0 = time.perf_counter()
    refused = 0
    for m in sample:
        if not cli.check(m, now=0.0)["allow"]:
            refused += 1
    check_s = time.perf_counter() - t0

    # Cost of the append-only check a client performs on every refresh. This
    # is the operation that lets a client detect a withdrawn statement without
    # holding the log, so its cost is the cost of not trusting the hub.
    n_log = len(iss.log)
    half = n_log // 2
    cproof = iss.log.consistency_proof(half, n_log)
    r_old, r_new = iss.log.root(half), iss.log.root(n_log)
    reps = 2000
    t0 = time.perf_counter()
    for _ in range(reps):
        MerkleLog.verify_consistency(half, n_log, r_old, r_new, cproof)
    consistency_us = (time.perf_counter() - t0) / reps * 1e6

    # What root-anchored revocation reaches, against the graph-free predicates a
    # hub could deploy without building anything. reach_named_only stays as the
    # definitional floor it always was, but it is no longer the only comparison.
    reach_root_anchored = len(trans)
    reach_named_only = 0        # a statement naming r alone, with no graph
    base = baselines.evaluate(vanished, children, set(downloads), downloads)

    widening = retroactive_widening(vanished, parents, children, downloads,
                                    list(downloads))

    arch_path, val_path = RESULTS / "archive.json", RESULTS / "validation.json"
    arch_escape = (archive_confirmed_escape(
        children, downloads, json.loads(arch_path.read_text()))
        if arch_path.exists() else None)
    disagree = (instrument_disagreement(json.loads(arch_path.read_text()),
                                        json.loads(val_path.read_text()))
                if arch_path.exists() and val_path.exists() else None)

    out = {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "census_n": len(downloads),
            "census_collected": census["provenance"]["collected_utc"],
            "removals_collected": rem["provenance"]["collected_utc"],
        },
        "removals": {
            "probed": rem["totals"]["probed"],
            "absent": len(vanished),
            "restricted": len(restricted),
            "by_state": rem["totals"]["by_state"],
        },
        "escape": {
            "direct_derivatives": len(direct),
            # The probe's own file reports an edge count, which is larger: a
            # merge naming two unresolvable parents is one artifact on two
            # edges. Stating both here so the two artifacts reconcile without
            # a reader having to work out which is which.
            "direct_derivative_edges": sum(
                len(rem["orphan_children"].get(p, ())) for p in vanished),
            "transitive_closure": len(trans),
            "closure_download_share": esc_dl / total_dl,
            "closure_downloads": esc_dl,
            "depth_histogram": dict(sorted(depth_hist.items())),
            "by_operation_class": dict(by_class),
            "max_closure": ranked[0] if ranked else None,
            "top_removals": ranked,
        },
        "revoke": {
            "statements": len(vanished),
            "ingest_total_s": ingest_s,
            "ingest_per_statement_ms": ingest_s / max(1, len(vanished)) * 1e3,
            "checks": len(sample),
            "check_total_s": check_s,
            "check_per_artifact_us": check_s / max(1, len(sample)) * 1e6,
            "refused_in_sample": refused,
            "reach_root_anchored": reach_root_anchored,
            "reach_named_only": reach_named_only,
            "baselines": base,
            "log_size": len(iss.log),
            "consistency_proof_nodes": len(cproof),
            "consistency_verify_us": consistency_us,
            "ingest_note": ("issuer-side proof generation recomputes the tree "
                            "per statement, so per-statement ingest grows with "
                            "log size; a production log keeps incremental "
                            "state. Client-side check cost is unaffected."),
        },
        "retroactive_widening": widening,
        "archive_confirmed_escape": arch_escape,
        "instrument_disagreement": disagree,
    }
    (RESULTS / "closure_real.json").write_text(json.dumps(out, indent=1))

    e = out["escape"]
    print(f"not publicly resolvable: {len(vanished):,}")
    print(f"  of which HTTP 401:     {len(restricted):,}")
    print(f"direct derivatives:      {e['direct_derivatives']:,}")
    print(f"transitive closure:      {e['transitive_closure']:,}")
    print(f"closure download share:  {e['closure_download_share']*100:.2f}%")
    print(f"depth histogram:         {e['depth_histogram']}")
    print(f"largest single closure:  {e['max_closure']}")
    r = out["revoke"]
    print(f"revoke: {r['statements']:,} statements, "
          f"{r['ingest_per_statement_ms']:.3f} ms/statement ingest, "
          f"{r['check_per_artifact_us']:.1f} us/check, "
          f"{r['refused_in_sample']:,} refused of {r['checks']:,}")
    for w in widening["arms"]:
        print(f"widening @ {w['omission']:.0%} omission: "
              f"{w['refused_before']:,} -> {w['refused_after']:,} refused "
              f"(+{w['gained']:,}, {w['gained_share_of_final']:.1%}) "
              f"with {w['statements_reissued']} statements reissued")
    if arch_escape:
        a = arch_escape["head_exhaustive"]
        print(f"archive-confirmed removals: {a['roots']} roots -> "
              f"{a['closure']:,} models, {a['deep']:,} deep, "
              f"{a['downloads']:,} downloads")
    if disagree:
        print(f"instrument disagreement: "
              f"{len(disagree['contradictions_confirming_arms'])} between the "
              f"confirming arms, "
              f"{len(disagree['contradictions_with_offline_arm'])} with the "
              f"offline arm")


if __name__ == "__main__":
    main()
