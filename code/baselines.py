"""Graph-free alternatives to root-anchored revocation, measured on the census.

Reporting that a statement naming one artifact reaches zero descendants is a
definition, not a result, and on its own it makes the comparison a strawman. A
hub that wanted to propagate a takedown today, with no derivation graph, still
has choices it could deploy this afternoon: refuse the named repository, refuse
everything under the same owner, or refuse everything whose identifier is built
out of the removed repository's name. Each is a predicate over identifiers, each
is measurable on the census, so we measure them.

Two asymmetries make the measurement worth having. Recall is scored against the
*declared* closure, which the rest of the paper shows is itself an undercount, so
every recall here is generous to the baseline. Over-refusal is scored the same
way and is therefore an upper bound in the other direction: an artifact that a
name heuristic blocks and the declared graph does not place in the closure may
still be a genuine undeclared derivative rather than a false positive. We report
both numbers with those directions attached instead of picking whichever reading
flatters the design.
"""

from __future__ import annotations

from collections import defaultdict, deque

# Prefilter width for the substring test. Any occurrence of a name inside a
# candidate begins with the name's first GRAM characters, so bucketing by that
# prefix is exact -- it discards non-matches, never matches.
GRAM = 4

# Below this length repo names collide by chance ("base", "v2"), so the name
# heuristic declines to fire. Same threshold as the adjudication instrument in
# validate_probe.py, deliberately: it is the same predicate.
MIN_NAME = 6


def _split(mid: str) -> tuple[str, str]:
    o, _, n = mid.partition("/")
    return o, n


def closure(roots, children: dict) -> set:
    seen, q = set(), deque(roots)
    while q:
        cur = q.popleft()
        for ch in children.get(cur, ()):
            if ch not in seen:
                seen.add(ch)
                q.append(ch)
    return seen


def name_heuristic_hits(roots, census_ids) -> set:
    """Census artifacts whose identifier is built from a removed name.

    Same predicate as validate_probe.name_derived, evaluated in the other
    direction: there we asked which children a parent's name generated, here we
    ask which of the census a set of removed names would sweep up. Owner-matched
    artifacts are excluded because owner_namespace already covers them and
    scoring one artifact against two baselines would double-count the reach.
    """
    by_gram: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in roots:
        r_owner, r_name = _split(r)
        rn = r_name.lower()
        if len(rn) < MIN_NAME:
            continue
        by_gram[rn[:GRAM]].append((r_owner, rn))
    if not by_gram:
        return set()

    hits = set()
    for mid in census_ids:
        c_owner, c_name = _split(mid)
        cn = c_name.lower()
        for i in range(len(cn) - GRAM + 1):
            for r_owner, rn in by_gram.get(cn[i:i + GRAM], ()):
                if r_owner != c_owner and cn.startswith(rn, i):
                    hits.add(mid)
                    break
            else:
                continue
            break
    return hits


def evaluate(roots, children: dict, census_ids: set, downloads: dict) -> dict:
    """Score each deployable predicate against the declared closure.

    `roots` are excluded from every refusal set: the question is what each
    approach reaches *past* the artifact that was named, which is the only thing
    the hub's own delete already does.
    """
    roots = set(roots)
    truth = closure(roots, children) - roots

    by_owner: dict[str, list[str]] = defaultdict(list)
    for mid in census_ids:
        by_owner[_split(mid)[0]].append(mid)

    direct = set()
    for r in roots:
        direct.update(children.get(r, ()))
    direct -= roots

    owner_ns = set()
    for r in roots:
        owner_ns.update(by_owner.get(_split(r)[0], ()))
    owner_ns -= roots

    sets = {
        "exact_name": set(),
        "owner_namespace": owner_ns,
        "name_heuristic": name_heuristic_hits(roots, census_ids) - roots,
        "declared_one_hop": direct,
        "root_anchored": truth,
    }

    n_truth = len(truth) or 1
    out = {
        "truth_closure": len(truth),
        "truth_note": ("the declared transitive closure, which Table 1 shows is "
                       "itself an undercount; recall below is therefore generous "
                       "to every baseline and over-refusal is an upper bound"),
        "arms": {},
    }
    for k, s in sets.items():
        over = s - truth
        out["arms"][k] = {
            "refused": len(s),
            "recall": len(s & truth) / n_truth,
            "over_refused": len(over),
            "over_refused_downloads": sum(downloads.get(m, 0) for m in over),
        }
    return out
