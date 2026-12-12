# Removal Without Revocation

Code and data for

> Phat T. Tran-Truong, Xuan-Bach Le, Chi Thanh Vi, and Son Ha. 2027.
> *Removal Without Revocation: Bounding What a Model-Hub Takedown Cannot Reach.*
> In 22nd ACM Asia Conference on Computer and Communications Security
> (ASIA CCS '27), July 12-16, 2027, Macau, Macao. ACM.
> https://doi.org/10.1145/3862624.3872454

The paper measures how far a takedown on Hugging Face reaches into the models
derived from the withdrawn one, and builds `Revoke`, a signed, logged withdrawal
mechanism that checks descent against a graph snapshot at load time.

## Layout

| Path | Contents |
|---|---|
| `code/` | the collectors, the analysis core, `Revoke` and its tests, and the scripts that emit every table and number |
| `eval/results/` | the raw measurement snapshots (census, probe, adjudication, archive, panel), each with a provenance record |
| `out/tables/` | created by `make tables` or `make verify`: every table and number the paper prints (git-ignored) |
| `artifact/` | reproduction tooling: `README.md` (three tiers), `CLAIMS.md` (each table and claim mapped to its command), `Makefile` |

## Quick start

CPython 3.9 or later, plus `cryptography` (for `Revoke`) and `requests` (for
the live collectors only).

    pip install cryptography requests pytest
    cd artifact
    make verify-tier1   # seconds: Revoke tests and the synthetic sweep, no data needed
    make verify         # about 26 minutes: recompute every table from eval/results/

`make verify` writes every table to `out/tables/` and checks each one against
`artifact/tables.sha256`, the SHA-256 digests of the tables printed in the
paper. Three wall-clock timings are masked before the comparison. The paper's
LaTeX sources are not in this repository. See `artifact/README.md` for what
each tier checks and how long it takes.

The snapshots hold public Hugging Face metadata only (model ids, tags,
download counts, HTTP status codes and archive capture times). Some model ids
on the hub contain strings that look like access tokens; they are repository
names as the hub lists them.
