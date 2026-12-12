# Artifact

Every number in the paper comes from one of these scripts. Results land in
`../eval/results/*.json`; `emit_real_tables.py` turns those into the `\prcr`
macros in `../out/tables/`, which is the only path by which a number reaches
the paper's PDF. No table is hand-edited. The LaTeX sources are not in this
repository; `../artifact/tables.sha256` holds digests of the published tables.

CPython 3.9 or later. `revoke.py` and its tests need `cryptography` (Ed25519);
`census.py`, `probe_full.py` and `removals.py` need `requests`. Everything else
uses the standard library.

## Reproducing the paper without network

These read the committed JSON and rewrite it. This is the path an artifact
reviewer should take first: it reproduces every headline number in minutes.

    python3 closure_real.py     # real removals -> surviving closure; Revoke over it
    python3 revoke_eval.py      # Revoke on the 200K-model graph; baselines; republishing arm
    python3 experiments.py      # synthetic closure coverage + over-revocation; emits 4 tables
    python3 emit_real_tables.py # emits the rest of ../out/tables/
    python3 -m pytest test_revoke.py test_retirement_policy.py   # 71 tests

`emit_real_tables.py` is idempotent: re-running the chain reproduces every table
byte-for-byte except the three wall-clock timings (`\revokeIngestMs`,
`\revokeClientMs`, `\revokeIngestFullMs`), which are measurements and vary by
a few percent per run. Sampling is seeded, so closure sizes, refusal counts and
baseline recalls are exact.

## Collection (network, hours, rate-limited)

Re-running these hits Hugging Face and the Wayback CDX API and will *not*
reproduce the committed numbers, because the hub changes daily — that
mutability is the paper's subject. The long passes — `probe_full.py`,
`validate_probe.py`, `sensitivity_arm.py`, `archive_oracle.py` — checkpoint to a
`.partial.json` as they go, so an interrupted run is not a lost one.

    census.py          200K-model census: declared parents, downloads, tags
    measure_lineage.py declaration rate over the download head
    retag.py           re-fetch raw tags; audit the tag-derived lower bound
    probe_full.py      probe all 33,594 declared parents the census did not observe
    removals.py        the earlier 3,000-parent courteous probe
    validate_probe.py  adjudicate unresolvable parents against owners' live catalogues
    typo_arm.py        near-neighbour arm, with its resolving-parent control
    sensitivity_arm.py inject synthetic phantoms; measure discriminator sensitivity
    rename_arm.py      does the platform signal a move rather than a death?
    archive_oracle.py  Wayback: archived 200 + present 401 = confirmed withdrawal
    panel.py           longitudinal panel round (see schedule_panel.sh)

`archive_oracle.py --resume` recomputes verdicts from cached captures without
issuing requests; it carries the earlier passes' request and error counts
forward, so `requests_issued` stays the cumulative load the measurement put on
the index and `requests_this_session` reports the recompute's own (zero).

## The mechanism

`revoke.py` is the implementation: a Merkle log with inclusion and consistency
proofs, signed removal statements, signed graph snapshots, and a client that
evaluates the revocation predicate against a snapshot at verification time.
`baselines.py` holds the graph-free predicates a hub could deploy instead, which
`revoke_eval.py` scores against it for recall and over-refusal.

The client rejects a future-dated tree head, so a benchmark must sign and verify
on one clock (`signed_tree_head(now=0.0)` with `check(..., now=0.0)`).

## Handling policy

Nothing is uploaded to a live hub, and no retracted, malicious or infringing
artifact is redistributed. The probes are unauthenticated and read-only, one
serial request per identifier, and stop on any non-200 status rather than
retrying around a rate limit; the paper's Ethical Considerations appendix states
the policy and its Instrument details appendix explains why the probe is
unauthenticated.
