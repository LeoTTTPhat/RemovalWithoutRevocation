"""Revoke driven over the real derivation graph.

IMPORTANT SCOPE NOTE. The revocation roots here are *hypothetical*, sampled from
artifacts that really exist in the census and really have declared descendants.
They are not observed takedowns. What this file measures is what \\sysname{}
would enforce over a real graph, and the cost of doing so -- not what any real
takedown left behind. For the observed population, see closure_real.py, which
drives the same mechanism from the parents the probe found unresolvable.

A first attempt at that probe was rate-limited by the hub (HTTP 429 on the great
majority of requests) and discarded rather than retried into the limit; the
probe that produced removals_full.json is the slower re-run.

Two quantities:

  reach    what root-anchored revocation refuses, against what a statement that
           named the artifact alone would refuse. This is a property of the real
           graph's shape, and it is the design argument of Section 6 in numbers.
  cost     ingest per statement (signature + Merkle inclusion proof) and
           enforcement per artifact (the ancestor predicate against a snapshot)
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import subprocess
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import baselines
from revoke import GraphSnapshot, Issuer, RemovalStatement, RevocationClient

RESULTS = Path(__file__).parent.parent / "eval" / "results"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


# Strings a card supplies where a parent name belongs but which name nothing.
# They are not declarations and counting them as edges inflates the graph.
PLACEHOLDERS = {"none", "null", "n/a", "na", "-", ""}


def build_graph(census: dict):
    parents, downloads = {}, {}
    for r in census["rows"]:
        mid = r["model_id"]
        downloads[mid] = r["downloads"]
        # Deduplicated: a card that names the same parent twice declares one
        # derivation, and counting it twice would put the edge total above the
        # number of distinct (child, parent) relations the graph actually has.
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
    return parents, dict(children), downloads


def closure(root, children) -> set:
    seen, q = set(), deque([root])
    while q:
        cur = q.popleft()
        for ch in children.get(cur, ()):
            if ch not in seen:
                seen.add(ch)
                q.append(ch)
    return seen


def depth_profile(root, children) -> dict:
    d, q = {}, deque([(root, 0)])
    while q:
        cur, k = q.popleft()
        for ch in children.get(cur, ()):
            if ch not in d or d[ch] > k + 1:
                d[ch] = k + 1
                q.append((ch, k + 1))
    hist = defaultdict(int)
    for v in d.values():
        hist[v] += 1
    return dict(sorted(hist.items()))


def _digest(artifact: str) -> str:
    """Stand-in for the removed content's digest.

    The census stores no weight hashes, so this is a deterministic label rather
    than a hash of anything. It is sound for what the arm measures --- whether
    the client's digest key fires on a byte-identical re-upload --- because that
    check is an equality test and the arm controls both sides of it. It measures
    nothing about hashing.
    """
    return f"sha256:{artifact}"


def republish_arm(cli, iss, roots, size: int) -> dict:
    """What the client catches when the retracted artifact is re-served.

    Section 3 names the republishing intermediary the important actor, and
    Section 5 asserts which of the client's three checks catches it. This
    measures the assertion instead of repeating it. Each republication takes a
    real artifact from a real revoked closure and re-serves it three ways, which
    differ in exactly the two signals the client can read:

      declared_finetune  a new identifier that names its parent. New bytes, so
                         no digest match; the ancestor predicate has an edge.
      verbatim_mirror    a new identifier under an unrelated owner, no declared
                         parent, byte-identical. No edge at all -- and nothing
                         for a fingerprinter to attribute either, since what it
                         would attribute is an equality -- so the graph cannot
                         see it and only the digest can.
      requantized        a new identifier, no declared parent, new bytes. Both
                         signals absent. The weights still carry the parent's
                         lineage, so a fingerprint-derived snapshot would hold
                         the edge; the deployed snapshot is declaration-derived
                         and does not, which is the gap and not an oversight.

    The republished artifacts are absent from the client's snapshot, as a new
    upload is, so `declared_finetune` is caught only because its statement-time
    parent is already a revoked root -- which is what root-anchoring buys.
    """
    modes = ("declared_finetune", "verbatim_mirror", "requantized")
    caught = {k: {"n": 0, "refused": 0, "by_graph": 0, "by_digest": 0}
              for k in modes}

    def uploaded(mode: str, root: str) -> str:
        return f"republisher/{mode}-{root.replace('/', '--')}"

    # The republications arrive as a new snapshot, which is how a deployment
    # would see them: uploads happen, the platform re-crawls, the client picks
    # the snapshot up. Only the fine-tune contributes an edge, because only it
    # declared one; the other two republish silently and enter the graph as
    # parentless artifacts.
    parents = dict(cli.snapshot.parents)
    for root in roots:
        parents[uploaded("declared_finetune", root)] = (root,)
    snap2 = GraphSnapshot("census-2", parents, 0.0)
    old = iss.log.root(size)
    psnap2 = iss.publish_snapshot(snap2)
    assert cli.refresh(iss.signed_tree_head(now=1.0),
                       iss.log.consistency_proof(size, len(iss.log)), now=1.0)
    assert cli.ingest_snapshot(snap2, psnap2, iss.log)
    assert old == iss.log.root(size), "log rewritten, not appended"

    for root in roots:
        for mode in modes:
            # Only the verbatim mirror carries the removed bytes, so only it can
            # match the digest the statement named. The requantization is the
            # same content in a different encoding, which is a different digest.
            d = cli.check(uploaded(mode, root), now=1.0,
                          content_digest=(_digest(root)
                                          if mode == "verbatim_mirror" else ""))
            c = caught[mode]
            c["n"] += 1
            if not d["allow"]:
                c["refused"] += 1
                c["by_digest" if "digest" in d["reason"] else "by_graph"] += 1
    for c in caught.values():
        c["rate"] = c["refused"] / c["n"] if c["n"] else 0.0
    return caught


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    ap.add_argument("--roots", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20270126)
    a = ap.parse_args()

    census = json.loads(a.census.read_text())
    parents, children, downloads = build_graph(census)

    # Hypothetical roots: artifacts with at least one declared descendant.
    candidates = [p for p, ch in children.items() if ch]
    rng = random.Random(a.seed)
    roots = rng.sample(candidates, min(a.roots, len(candidates)))

    sizes = [len(closure(r, children)) for r in roots]
    deep = [r for r in roots if max(depth_profile(r, children) or {0: 0}) >= 2]

    # One BFS over all roots at once. Summing per-root profiles would count a
    # model reachable from two roots twice, so the histogram would not add up
    # to the closure it is meant to describe.
    agg_depth = defaultdict(int)
    rootset = set(roots)
    _seen, _q = {}, deque((r, 0) for r in roots)
    while _q:
        cur, k = _q.popleft()
        for ch in children.get(cur, ()):
            if ch not in _seen or _seen[ch] > k + 1:
                _seen[ch] = k + 1
                _q.append((ch, k + 1))
    # A root that is itself a descendant of another root is refused by its own
    # statement, so counting it here would credit the closure with reach it did
    # not supply -- and would put this total two above the baseline arm's, which
    # subtracts the roots.
    for m, v in _seen.items():
        if m not in rootset:
            agg_depth[v] += 1
    agg_depth = dict(sorted(agg_depth.items()))

    # ---- Revoke over the real graph -----------------------------------
    iss = Issuer("hub")
    snap = GraphSnapshot("census-1", parents, 0.0)
    psnap = iss.publish_snapshot(snap)
    cli = RevocationClient(iss.pub_bytes())

    # Split by who pays. Publishing is the issuer's batch cost; verifying
    # inclusion against a gossiped head is the client's. Timing them together
    # let the paper call the total issuer-side when part of it is not.
    t0 = time.perf_counter()
    pubs = [iss.publish_removal(RemovalStatement(r, (), _digest(r), "policy",
                                                 "hub", 0.0))
            for r in roots]
    issuer_s = time.perf_counter() - t0

    # One clock for issuer and client. The head's timestamp is inside its
    # signature and the client refuses a future-dated head, so signing at wall
    # time and verifying at t=0 is a rejection, not a benchmark.
    t0 = time.perf_counter()
    assert cli.refresh(iss.signed_tree_head(now=0.0), now=0.0)
    assert cli.ingest_snapshot(snap, psnap, iss.log)
    for pub in pubs:
        assert cli.ingest_removal(pub, iss.log)
    client_s = time.perf_counter() - t0
    ingest_s = issuer_s + client_s

    # Random, not the first 50k. The census is download-sorted, so a prefix is
    # the head of the distribution, where models carry longer declared ancestry
    # and the ancestor predicate therefore does more work than it does on a
    # typical artifact. Timing the head would overstate the enforcement cost.
    sample = rng.sample(list(downloads), min(50000, len(downloads)))
    t0 = time.perf_counter()
    refused = sum(0 if cli.check(m, now=0.0)["allow"] else 1 for m in sample)
    check_s = time.perf_counter() - t0

    reached = set()
    for r in roots:
        reached |= closure(r, children)
    reached -= rootset

    republish = republish_arm(cli, iss, roots, len(iss.log))

    out = {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "census_n": len(downloads),
            "scope": ("revocation roots are HYPOTHETICAL, sampled from real "
                      "artifacts with real declared descendants; they are not "
                      "observed takedowns"),
            "first_probe_attempt": ("rate-limited by the hub (HTTP 429 on the "
                                    "majority of requests) and discarded; the "
                                    "slower re-run produced removals_full.json"),
        },
        "graph": {
            "models": len(downloads),
            "declared_edges": sum(len(v) for v in parents.values()),
            "artifacts_with_descendants": len(candidates),
            "roots_sampled": len(roots),
            "closure_size_mean": statistics.mean(sizes) if sizes else 0,
            "closure_size_median": statistics.median(sizes) if sizes else 0,
            "closure_size_max": max(sizes) if sizes else 0,
            "roots_with_depth_ge_2": len(deep),
            "depth_histogram": dict(agg_depth),
        },
        "revoke": {
            "statements": len(roots),
            "log_size": len(iss.log),
            "ingest_per_statement_ms": ingest_s / max(1, len(roots)) * 1e3,
            "issuer_per_statement_ms": issuer_s / max(1, len(roots)) * 1e3,
            "client_per_statement_ms": client_s / max(1, len(roots)) * 1e3,
            "checks": len(sample),
            "check_per_artifact_us": check_s / max(1, len(sample)) * 1e6,
            "refused_in_sample": refused,
            "reach_root_anchored": len(reached),
            "reach_named_only": 0,
            "baselines": baselines.evaluate(roots, children, set(downloads),
                                            downloads),
            "republishing_intermediary": republish,
        },
    }
    (RESULTS / "revoke_eval.json").write_text(json.dumps(out, indent=1))
    g, v = out["graph"], out["revoke"]
    print(f"graph: {g['models']:,} models, {g['declared_edges']:,} edges, "
          f"{g['artifacts_with_descendants']:,} artifacts with descendants")
    print(f"roots: {g['roots_sampled']} sampled; closure mean "
          f"{g['closure_size_mean']:.1f}, median {g['closure_size_median']}, "
          f"max {g['closure_size_max']}")
    print(f"depth histogram: {g['depth_histogram']}")
    print(f"revoke: {v['ingest_per_statement_ms']:.3f} ms/statement, "
          f"{v['check_per_artifact_us']:.1f} us/check, "
          f"reach {v['reach_root_anchored']:,} vs {v['reach_named_only']} named-only")
    print("republishing intermediary:")
    for mode, c in v["republishing_intermediary"].items():
        print(f"  {mode:18s} {c['refused']}/{c['n']} refused "
              f"({c['rate']*100:.0f}%)  graph={c['by_graph']} "
              f"digest={c['by_digest']}")


if __name__ == "__main__":
    main()
