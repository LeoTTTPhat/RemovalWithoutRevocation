"""What fraction of family shorthands does the discriminator actually catch?

`validate_probe.py` measures the shorthand discriminator's specificity against a
control arm of parents that resolve, and then pins its *sensitivity* at 1,
because there were no known phantoms to miss. That assumption is conservative in
the direction the paper cares about --- perfect sensitivity yields the smallest
phantom share and so the largest disappearance ceiling --- but it has an
unwelcome consequence. Corrected phantom counts land below the control arm's own
false-positive rate, the correction clamps at zero, and the ceiling comes back
equal to the raw rate for arithmetic reasons rather than empirical ones. A
ceiling that cannot move is not a measurement.

It can be unpinned, because phantoms can be manufactured with known ground truth.
The construction:

  1. Take a live model whose name carries an official release affix, e.g.
     `owner/Foo-Instruct`.
  2. Strip the affix to get `owner/Foo`, the name a careless uploader would
     write when they meant the affixed one. This is precisely the error the
     discriminator exists to detect.
  3. Keep it only if it does not resolve. Then it names no repository, was never
     removed, and is a phantom *by construction* rather than by adjudication.
  4. Run the unmodified discriminator on it and record whether the veto fires.

The catch rate over that population is the discriminator's sensitivity, measured
rather than assumed.

That alone would flatter the instrument, because the affix family is exactly
what the veto keys on and the stripped sibling is live by construction, so a
high catch rate there is close to a restatement of the rule. The measurement is
only informative next to a class the veto should *not* catch, so we build a
second one the same way: perturb a live name by a single character --- the
deletion, substitution or transposition a careless uploader actually makes ---
and keep it when it does not resolve. Such a name has no affixed sibling, so
nothing in the rule can fire on it.

Reporting both is the point. Sensitivity is not one number for this
discriminator; it is near 1 on shorthands and near 0 on typos, and the true
figure depends on a mix of phantom kinds that nobody can observe. That is why
the paper may not convert its adjudication into a statement about phantoms in
general, only into one about shorthand phantoms, and the two arms here are what
license the narrower claim and forbid the wider one.

The discriminator is imported from validate_probe rather than reimplemented.
Measuring the sensitivity of a second copy would measure nothing.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from validate_probe import (OFFICIAL_PREFIX, OFFICIAL_SUFFIX, Hub, _commit,
                            _split, _wilson, live_verdict)

RESULTS = Path(__file__).parent.parent / "eval" / "results"


def strip_candidates(census_path: Path) -> list[tuple[str, str]]:
    """(affixed live model, stripped shorthand) for every strippable name.

    The stripped name is dropped when the census already lists it, since a
    shorthand that names a live repository is not a phantom and the probe would
    only rediscover that.
    """
    census = json.loads(census_path.read_text())
    live = {r["model_id"] for r in census["rows"]}
    live_lower = {m.lower() for m in live}
    out: list[tuple[str, str]] = []
    for mid in sorted(live):
        if mid.count("/") != 1:
            continue
        owner, name = _split(mid)
        for suf in OFFICIAL_SUFFIX:
            if name.endswith(suf) and len(name) > len(suf) + 2:
                cand = f"{owner}/{name[:-len(suf)]}"
                if cand.lower() not in live_lower:
                    out.append((mid, cand))
                break
        else:
            for pre in OFFICIAL_PREFIX:
                if name.startswith(pre) and len(name) > len(pre) + 2:
                    cand = f"{owner}/{name[len(pre):]}"
                    if cand.lower() not in live_lower:
                        out.append((mid, cand))
                    break
    return out


def typo_candidates(census_path: Path, rng: random.Random
                    ) -> list[tuple[str, str]]:
    """(live model, single-character corruption) for names long enough to corrupt.

    One edit only, and never inside the owner, because the discriminator is
    scoped to an owner's catalogue and corrupting the owner would test routing
    rather than the veto.
    """
    census = json.loads(census_path.read_text())
    live = {r["model_id"] for r in census["rows"]}
    live_lower = {m.lower() for m in live}
    out: list[tuple[str, str]] = []
    for mid in sorted(live):
        if mid.count("/") != 1:
            continue
        owner, name = _split(mid)
        if len(name) < 8:
            continue
        i = rng.randrange(1, len(name) - 1)
        kind = rng.choice(("delete", "substitute", "transpose"))
        if kind == "delete":
            cand_name = name[:i] + name[i + 1:]
        elif kind == "substitute":
            repl = rng.choice("abcdefghijklmnopqrstuvwxyz0123456789")
            if repl == name[i].lower():
                continue
            cand_name = name[:i] + repl + name[i + 1:]
        else:
            if name[i] == name[i + 1]:
                continue
            cand_name = name[:i] + name[i + 1] + name[i] + name[i + 2:]
        cand = f"{owner}/{cand_name}"
        if cand.lower() not in live_lower:
            out.append((mid, cand))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", type=Path, default=RESULTS / "census.json")
    ap.add_argument("--arm", choices=("affix", "typo"), default="affix")
    ap.add_argument("--n", type=int, default=200,
                    help="synthetic shorthands to probe")
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--delay", type=float, default=0.7)
    ap.add_argument("--out", type=Path, default=RESULTS / "sensitivity.json")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    cands = (strip_candidates(a.census) if a.arm == "affix"
             else typo_candidates(a.census, rng))
    sample = rng.sample(cands, min(a.n, len(cands)))
    print(f"{len(cands)} {a.arm} candidates in census; probing {len(sample)}",
          file=sys.stderr)

    hub = Hub(a.delay)
    started = time.time()
    tally: dict[str, int] = defaultdict(int)
    detail: dict = {}
    caught = missed = 0
    ck = a.out.with_suffix(".partial.json")

    for i, (src, cand) in enumerate(sample, 1):
        v = live_verdict(hub, cand)
        v["source"] = src
        detail[cand] = v
        tally[v["verdict"]] += 1
        # A shorthand that resolves is a live repository, so it is not a
        # synthetic phantom and leaves the denominator entirely.
        if v["verdict"] != "resolves":
            if v["verdict"] == "phantom_suspected":
                caught += 1
            else:
                missed += 1
        if i % 25 == 0 or i == len(sample):
            print(f"  {i}/{len(sample)} ({hub.requests} req, "
                  f"{time.time()-started:.0f}s) caught {caught} "
                  f"missed {missed} " + json.dumps(dict(tally)),
                  file=sys.stderr, flush=True)
            ck.write_text(json.dumps(detail, indent=1))

    n_known = caught + missed
    sens = caught / n_known if n_known else 0.0
    ci = _wilson(caught, n_known)

    out = {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "requests_issued": hub.requests, "transport_errors": hub.errors,
            "seed": a.seed, "delay_s": a.delay, "arm": a.arm,
            "wall_clock_s": round(time.time() - started, 1),
            "description": (
                ("synthetic family shorthands built by stripping an official "
                 "release affix from a live model name"
                 if a.arm == "affix" else
                 "synthetic typos built by one character deletion, "
                 "substitution or transposition inside a live model name")
                + ", kept only when the result does not resolve, then put to "
                  "the unmodified discriminator of "
                  "validate_probe.live_verdict"),
        },
        "population": {
            "candidates_in_census": len(cands),
            "probed": len(sample),
            "resolved_and_discarded": tally.get("resolves", 0),
            "known_phantoms": n_known,
        },
        "tally": dict(tally),
        "sensitivity": sens,
        "sensitivity_ci95": ci,
        "caught": caught,
        "missed": missed,
        "scope": (
            "Sensitivity is class-conditional and must not be quoted as the "
            "discriminator's sensitivity in general. The affix arm is the "
            "class the veto is built for and its live sibling is guaranteed "
            "present, so a high figure there confirms the rule fires but "
            "little else. The typo arm is a class with no affixed sibling, so "
            "a low figure there is the veto's blindness rather than its "
            "failure. The phantom mix in the real unresolvable population is "
            "unobservable, so no single sensitivity can be substituted into "
            "Rogan-Gladen; the paper therefore restricts its adjudication "
            "claim to shorthand phantoms."),
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f"\nknown synthetic phantoms: {n_known} "
          f"({tally.get('resolves', 0)} discarded as live)")
    print(f"caught {caught}, missed {missed}")
    print(f"sensitivity {sens*100:.1f}% "
          f"95% CI [{ci[0]*100:.1f}, {ci[1]*100:.1f}]")
    for k, v in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"  {k:20s} {v}")


if __name__ == "__main__":
    main()
