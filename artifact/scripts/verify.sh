#!/usr/bin/env bash
# The offline reproduction path: no network, no credentials, deterministic.
#
# Tier 1 needs nothing but a Python interpreter. Tier 2 additionally needs the
# released snapshots under eval/results/. Both are re-run on every invocation
# rather than cached, because a verification that can be satisfied by a stale
# output verifies nothing.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-python3}"
TABLES="$ROOT/out/tables"
CHECK="$PY $HERE/check_tables.py $TABLES"
TIER="${1:-2}"

step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

cd "$ROOT/code"

step "Tier 1a: Revoke property tests (no network, no data)"
$PY -m pytest test_revoke.py test_retirement_policy.py -q

step "Tier 1b: synthetic closure sweep, fixed seed (no network, no data)"
$PY experiments.py --out "$TABLES" --results "$ROOT/eval/results"
$CHECK --only closure-coverage.tex macros.tex

if [ "$TIER" = "1" ]; then
  echo; echo "Tier 1 complete. Re-run without arguments for tier 2."
  exit 0
fi

if [ ! -s "$ROOT/eval/results/census.json" ]; then
  echo
  echo "Tier 2 needs the released snapshots in eval/results/ and census.json" >&2
  echo "is missing or empty. Tier 1 above stands on its own." >&2
  exit 1
fi

step "Tier 2a: closure and Revoke over the real declared graph"
$PY closure_real.py

step "Tier 2b: Revoke over sampled hypothetical roots"
$PY revoke_eval.py

step "Tier 2c: emit every table, figure macro and inline number"
$PY emit_real_tables.py

step "Checking every regenerated table against the paper"
$CHECK

echo
echo "Offline verification complete. Every number in the paper was recomputed"
echo "from the released snapshots into out/tables/ and matches the paper."
