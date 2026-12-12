# Artifact — *Removal Without Revocation*

This folder holds the reproduction tooling for the paper *Removal Without
Revocation: Bounding What a Model-Hub Takedown Cannot Reach* (ASIA CCS '27,
https://doi.org/10.1145/3862624.3872454). The code and the measurement
snapshots sit next to it in the repository (`../code`, `../eval/results`); the
scripts here run them in place. The paper's LaTeX sources are not included:
regenerated tables are checked against digests of the published ones. Run every
command below from this folder.

```
artifact/
  README.md        this file — what is here, how to run it
  CLAIMS.md        every table, figure and section claim → the command that reproduces it
  Makefile         verify / tables / package / scan
  tables.sha256    digests of the generated tables as printed in the paper
  scripts/
    verify.sh      the offline reproduction path
    check_tables.py  compare regenerated tables with tables.sha256
    package.sh     assemble the anonymised release bundle into dist/
    anon_scan.py   scan for anything that would break double-blind review
  dist/            build output (git-ignored)
```

What the bundle contains, and where it comes from in the repository:

| In the bundle | Staged from | What it is |
|---|---|---|
| `code/` | `code/*.py` | 20 scripts: 10 collectors, the analysis core, `Revoke`, the emitters |
| `eval/results/` | `eval/results/*.json` | the raw measurement snapshots, not just aggregates |
| `tables.sha256` | `artifact/tables.sha256` | digests of the published tables, used by `verify.sh` |
| `MANIFEST.md` | generated | every file with its size and SHA-256 |

## Requirements

CPython 3.9 or later. The offline path needs **only the standard library**.
Two third-party packages are needed beyond it:

- `cryptography` — Ed25519 signatures in `revoke.py`
- `requests` — the hub-facing collectors only (tier 3)

## Three tiers

Reproduction is split by what it costs you, so a reviewer can stop at any point
and still have checked something real.

### Tier 1 — seconds, no network, no data

```
make verify-tier1
```

Runs the 71 `Revoke` tests (split-view, tree-head acceptance, staleness
grading, the retirement statement and the descendant policy) and the synthetic
closure sweep, which is seeded and
generates its own graphs. This tier reproduces Table 5 and every claim in §4.1
and needs nothing from us but the source.

### Tier 2 — about 26 minutes, no network, needs the released snapshots

```
make verify
```

Recomputes the derivation graph, the surviving closure, the widening sweep, the
baselines and `Revoke` over the real graph, then re-emits **every** table,
figure coordinate and inline number in the paper into `../out/tables/` and
checks each file against `tables.sha256`. This is the tier that checks the
claim that no number in the paper was typed by hand. The three wall-clock
timings (`\revokeIngestMs`, `\revokeClientMs`, `\revokeIngestFullMs`) vary by a
few percent per run, so their digits are masked before the comparison.

Measured on one unisolated core, the same conditions as §5.5's timings:

| Step | Wall clock |
|---|---:|
| `test_revoke.py`, `test_retirement_policy.py` — 71 tests | 0.4 s |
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
