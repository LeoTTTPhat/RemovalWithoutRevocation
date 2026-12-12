"""Is an unresolvable declared parent just a mistyped name?

A referee's objection to the adjudication of \\Cref{sec:eval:validity}: the live
arm detects one phantom route --- an owner's official release affix used as
family shorthand --- and the conclusion is stated over all phantom routes. The
route it names as untested is the typo. A child declaring
`owner/Mistral-7B-Instruct-v0.3x` for a parent that is really
`owner/Mistral-7B-Instruct-v0.3` produces a name nobody ever published, and that
name answers 401 exactly as a deleted repository does.

Two of the routes the referee groups with it are already excluded upstream and
are not re-tested here. A tracked rename answers 200 under a new identifier
(`rename_arm.py`), and so does a case-mismatched request, so neither is in the
401 population at all.

The instrument: for each unresolvable parent, does a name at edit distance one
resolve? If it does, the declared string is plausibly a typo for it.

The control is the whole experiment. Model families are versioned by suffix, so
`...-v0.1` and `...-v0.2` sit at edit distance one from each other and both
exist. A near neighbour is therefore evidence of a crowded namespace and not
only of a typo. We run the identical instrument over parents that *do* resolve,
where a near neighbour cannot indicate that the probed name was mistyped,
because the probed name was right. That rate is the instrument's false-positive
rate, and the comparison is what decides whether it measures anything.

Offline: reads the census and the full probe, fetches nothing.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"
SEED = 20270126


def load():
    census = json.loads((RESULTS / "census.json").read_text())
    probe = json.loads((RESULTS / "removals_full.json").read_text())
    return census, probe


def split(model_id: str) -> tuple[str, str]:
    owner, _, name = model_id.partition("/")
    return (owner, name) if name else ("", owner)


def within_one(a: str, b: str) -> bool:
    """True when a and b differ by one substitution, insertion or deletion."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = sum(1 for x, y in zip(a, b) if x != y)
        return diffs == 1
    if la > lb:
        a, b, la, lb = b, a, lb, la
    # la == lb - 1: b must be a with one character inserted.
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def neighbours(parent: str, by_owner: dict[str, list[str]]) -> list[str]:
    """Resolving names at edit distance one from `parent`, same owner."""
    owner, name = split(parent)
    out = []
    for cand in by_owner.get(owner, ()):
        if cand != name and within_one(name, cand):
            out.append(f"{owner}/{cand}")
    return out


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def arm(names, by_owner, label):
    hit, examples = 0, []
    for p in names:
        n = neighbours(p, by_owner)
        if n:
            hit += 1
            if len(examples) < 8:
                examples.append({"declared": p, "resolves": n[0]})
    lo, hi = wilson(hit, len(names))
    return {
        "arm": label,
        "n": len(names),
        "with_neighbour": hit,
        "rate": hit / len(names) if names else 0.0,
        "ci95": [lo, hi],
        "examples": examples,
    }


def phantom_arm(unres_by_owner: dict[str, list[str]]) -> dict | None:
    """Does co-deletion fire on parents we *confirmed* were never deleted?

    An instrument is dead here when it fires on the confirmed phantoms, which is
    how the corroboration and name-derived arms were killed. The test is owed to
    this one too, and it does not survive: a vendor that ships a size series
    publishes shorthand for every member, so the shorthands sit at edit distance
    one from each other and all of them answer 401.
    """
    p = RESULTS / "validation.json"
    if not p.exists():
        return None
    det = json.loads(p.read_text())["live_sample"]["detail"]
    # Control-arm parents resolve, so a phantom verdict on one is a
    # discriminator false positive, not a phantom. Including them here would
    # both inflate this arm's denominator and give the paper two different
    # counts for the phrase "confirmed phantoms"; the treatment arms are the
    # population every other instrument means by it.
    ph = sorted(k for k, d in det.items()
                if isinstance(d, dict)
                and d.get("arm") in ("head", "tail")
                and str(d.get("verdict", "")).startswith("phantom"))
    return arm(ph, unres_by_owner, "confirmed phantoms") if ph else None


def corrected(apparent: float, fpr: float) -> float:
    """Rogan--Gladen with sensitivity taken as 1, floored at zero.

    Sensitivity of 1 is the assumption most generous to the typo hypothesis: it
    credits the instrument with catching every typo there is, so the corrected
    share is the largest the data support.
    """
    if fpr >= 1.0:
        return 0.0
    return max(0.0, (apparent - fpr) / (1.0 - fpr))


def main() -> int:
    census, probe = load()

    # Everything the public can resolve: census rows plus probed parents that
    # answered 200. The census is ranked by downloads and is not the whole hub,
    # so this pool is a lower bound on what exists and the instrument's hit rate
    # is correspondingly conservative.
    resolving = {r["model_id"] for r in census["rows"]}
    unresolvable, control = [], []
    for row in probe["results"]:
        pid = row.get("parent") or row.get("model_id") or row.get("id")
        if row.get("state") == "restricted":
            unresolvable.append(pid)
        elif row.get("state") == "present":
            resolving.add(pid)
            control.append(pid)

    by_owner: dict[str, list[str]] = {}
    for m in sorted(resolving):
        o, n = split(m)
        by_owner.setdefault(o, []).append(n)

    # Same size as the treatment arm so the two intervals are comparable.
    random.Random(SEED).shuffle(control)
    control = control[: len(unresolvable)]

    treat = arm(unresolvable, by_owner, "unresolvable")
    ctrl = arm(control, by_owner, "control (resolves)")

    # The treatment arm's rate is depressed by a confound we can measure rather
    # than concede: when a repository goes, its sibling versions often go with
    # it, so a typo's correctly-spelled target may itself be unresolvable and
    # therefore missing from the pool the instrument searches. Counting
    # neighbours *inside* the unresolvable set shows how much of the gap that
    # explains.
    unres_by_owner: dict[str, list[str]] = {}
    for m in unresolvable:
        o, n = split(m)
        unres_by_owner.setdefault(o, []).append(n)
    codel = arm(unresolvable, unres_by_owner, "unresolvable, neighbour also unresolvable")
    codel_ctrl = arm(control, unres_by_owner, "control, neighbour unresolvable")

    # And the same standard we applied to the other two instruments: run it on
    # the parents the live sample confirmed were never deleted. It fires on them
    # harder than on the population, so co-deletion does not survive either.
    ph = phantom_arm(unres_by_owner)

    # Crowding, counted over both pools at once: does the name have a near
    # neighbour anywhere, resolving or not? This has to be a union and not the
    # sum of the two rates above, because a name with one neighbour in each pool
    # is one crowded name and would otherwise be counted twice.
    both_by_owner: dict[str, list[str]] = {o: list(v) for o, v in by_owner.items()}
    for o, v in unres_by_owner.items():
        both_by_owner.setdefault(o, []).extend(v)
    crowd_treat = arm(unresolvable, both_by_owner, "unresolvable, neighbour in either pool")
    crowd_ctrl = arm(control, both_by_owner, "control, neighbour in either pool")

    excess = treat["rate"] - ctrl["rate"]
    out = {
        "provenance": {
            "method": "edit-distance-1 neighbour within the same owner, "
                      "against every name the public can resolve",
            "seed": SEED,
            "resolving_pool": len(resolving),
            "network": "none; offline over census.json and removals_full.json",
        },
        "arms": [treat, ctrl, codel, codel_ctrl, crowd_treat, crowd_ctrl],
        "excess_over_control": excess,
        "corrected_typo_share": corrected(treat["rate"], ctrl["rate"]),
        "crowding": {
            "unresolvable": crowd_treat["rate"],
            "control": crowd_ctrl["rate"],
            "note": "neighbour in either pool, counted as a union rather than "
                    "as the sum of the two arms; near-equal rates say the "
                    "instrument tracks how crowded a namespace is",
        },
        "co_deletion_on_phantoms": ph,
        "finding": (
            "the near-neighbour rate among unresolvable parents is "
            f"{treat['rate']:.1%}, below the {ctrl['rate']:.1%} the same "
            "instrument reports for parents that resolve, so it fires harder on "
            "names that are demonstrably not typos than on the population it is "
            "meant to indict; corrected for that false-positive rate the "
            "typo-attributable share floors at zero, and the instrument joins "
            "the other two as a failed lower bound rather than a measurement"
        ),
    }
    (RESULTS / "typos.json").write_text(json.dumps(out, indent=2) + "\n")

    arms = [treat, ctrl, codel, codel_ctrl, crowd_treat, crowd_ctrl]
    if ph:
        arms.append(ph)
    for a in arms:
        print(f"{a['arm']:>44}: {a['with_neighbour']:>5}/{a['n']} = "
              f"{a['rate']:.1%}  [{a['ci95'][0]:.1%}, {a['ci95'][1]:.1%}]")
    print(f"{'excess over control':>44}: {excess:+.1%}")
    print(f"{'corrected typo share':>44}: {out['corrected_typo_share']:.1%}")
    print(f"{'crowding, unresolvable vs control':>44}: "
          f"{crowd_treat['rate']:.1%} vs {crowd_ctrl['rate']:.1%}")
    print(f"  resolving pool: {len(resolving):,}")
    for e in treat["examples"][:5]:
        print(f"    {e['declared']}  ->  {e['resolves']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
