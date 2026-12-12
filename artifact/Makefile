# Artifact entry points. Everything here drives the repository's own code; the
# artifact assembles a release, it does not hold a second copy of the project.

SHELL := /bin/bash
NAMES ?=

.PHONY: help verify verify-tier1 tables package scan clean

help:
	@echo "make verify        offline reproduction, tiers 1 and 2 (see README)"
	@echo "make verify-tier1  tier 1 only: needs no released data"
	@echo "make tables        regenerate every table, figure macro and number in out/tables/"
	@echo "make package       build the anonymised release bundle in dist/"
	@echo "make scan          anonymity scan of the working tree"
	@echo "                   NAMES='Ada Lovelace,Somewhere University' make scan"
	@echo "make clean         remove dist/"

verify:
	@bash scripts/verify.sh 2

verify-tier1:
	@bash scripts/verify.sh 1

tables:
	cd ../code && python3 experiments.py --out ../out/tables --results ../eval/results
	cd ../code && python3 emit_real_tables.py

package:
	@bash scripts/package.sh $(if $(NAMES),--names "$(NAMES)",)

# Scanning the working tree rather than the bundle catches a leak before it is
# packaged. ANON_NAMES is read by the scanner; it is never stored in the repo.
scan:
	@ANON_NAMES="$(NAMES)" python3 scripts/anon_scan.py .. || true

clean:
	rm -rf dist
