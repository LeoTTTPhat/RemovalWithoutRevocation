# Artifact — *Removal Without Revocation*

This is the artifact tooling for the paper *Removal Without Revocation:
Bounding What a Model-Hub Takedown Cannot Reach*. It is the artifact's front
door and its build system, and it holds no copy of the code or the data: a second copy under `artifact/` would go stale the
first time either changed, and a stale artifact is worse than none because it
looks current. `make package` stages a release from the working tree instead, so the scripts,
the measurement snapshots and the paper sources are assembled from the project
tree at build time rather than committed here.

```
artifact/
  README.md        this file — what is here, how to run it
  CLAIMS.md        every table, figure and section claim → the command that reproduces it
  Makefile         verify / tables / package / scan
  scripts/
    verify.sh      the offline reproduction path
    package.sh     assemble the anonymised release bundle into dist/
    anon_scan.py   scan for anything that would break double-blind review
  dist/            build output (git-ignored)
```

What the bundle contains, and where it comes from in the repository:

| In the bundle | Staged from | What it is |
|---|---|---|
| `code/` | `code/*.py` | 20 scripts: 10 collectors, the analysis core, `Revoke`, the emitters |
| `eval/results/` | `eval/results/*.json` | the raw measurement snapshots, not just aggregates |
| `paper/` | `paper/` | LaTeX sources, generated tables, figures, bibliography |
| `MANIFEST.md` | generated | every file with its size and SHA-256 |

## Requirements

CPython 3.9 or later. The offline path needs **only the standard library**.
Two third-party packages are needed beyond it:

- `cryptography` — Ed25519 signatures in `revoke.py`
- `requests` — the hub-facing collectors only (tier 3)

`tectonic` builds the paper, and is optional: `verify.sh` skips that step and
says so if it is absent.

## Three tiers

Reproduction is split by what it costs you, so a reviewer can stop at any point
and still have checked something real.

### Tier 1 — seconds, no network, no data

```
make verify-tier1
```

Runs the 54 `Revoke` property tests (split-view, tree-head acceptance,
staleness grading) and the synthetic closure sweep, which is seeded and
generates its own graphs. This tier reproduces Table 5 and every claim in §4.2
and needs nothing from us but the source.

### Tier 2 — about 26 minutes, no network, needs the released snapshots

```
make verify
```

Recomputes the derivation graph, the surviving closure, the widening sweep, the
baselines and `Revoke` over the real graph, then re-emits **every** table,
figure coordinate and inline number in the paper, and rebuilds the PDF if
`tectonic` is present. This is the tier that checks the claim that no number in
the paper was typed by hand: it overwrites `paper/tables/` from the snapshots,
so `git diff` afterwards should be empty.

Measured on one unisolated core, the same conditions as §5.5's timings:

| Step | Wall clock |
|---|---:|
| `test_revoke.py` — 54 property tests | 0.3 s |
| `experiments.py` — synthetic sweep | 6.2 s |
| `closure_real.py` — closure, widening, republish arms | **1533.7 s** |
| `emit_real_tables.py` — every table, figure macro, inline number | 2.5 s |

`closure_real.py` dominates, and knowing why saves you guessing whether it has
hung: the widening sweep runs 4 omission rates × 2 arms × 5 replicates, and each
of those 40 runs re-ingests all 6,067 removal statements, paying the quadratic
inclusion-proof cost §5.5 reports about the ingest path. It streams no progress
— expect roughly 25 minutes of silence, then output.

The path is deterministic. Re-running it over the same snapshots returns the
same 9,459-model closure, the same 309-model largest closure, and the same
3,131-artifact widening gain at 30% omission. If yours differ, that is a finding
and we would like to hear about it.

### Tier 3 — hours, live, and it will not match

The collectors in `CLAIMS.md` marked "touches the network" re-run the
measurement against the live hub and a third-party web archive. They need no
credentials. They are slow **by design**: the request rate is hard-coded, not
configurable, for the reason the paper's Ethical Considerations appendix gives —
our first probe run was rate-limited after being set too fast, we discarded it,
and re-ran at a sixth of the rate. The full probe takes about 5.8 hours.

A tier-3 re-run **will not reproduce our numbers**, and that is expected. The
hub changes; §5.4 documents it changing under our own instrument mid-study.
Every snapshot carries a provenance record — source commit, interpreter version,
platform, endpoint, request rate, throttle count, collection timestamp — so a
re-run that disagrees is a second observation, not a failed reproduction.

## Before uploading

```
NAMES='Your Name,Your Institution' make scan
make package NAMES='Your Name'
```

`anon_scan.py` looks for two things: *structural* leaks whose shape identifies
someone regardless of who they are (home-directory paths, e-mail addresses, git
remotes, private keys, ORCIDs), and *names* you supply. Names are matched on
word boundaries and are never stored in the repository — pass them on the
command line or in `ANON_NAMES`, so the scanner itself carries no identity and
is safe to ship inside the artifact it checks.

Read every hit. A repository name in the census can legitimately contain a
name-like substring; ours turned up exactly one, a model called
`nelsonhawk/…`, and nothing real. A home-directory path never can.

Two hits are expected on a clean tree, and both are the tool working:
`paper/main.tex` carries two `@example.org` placeholder addresses in the author
block. That domain is IANA-reserved for documentation, and the addresses are
suppressed during review by the class's `anonymous` option — but they are also the exact place a real
address would appear once the camera-ready fills that block in, which is why
the scan flags their shape rather than trusting their content.

`make package` runs the scan itself and refuses to build a bundle that fails it.

## Licensing

Not set. Choose one before release — artifact evaluation generally requires an
explicit licence, and the measurement snapshots and the code may warrant
different ones.
