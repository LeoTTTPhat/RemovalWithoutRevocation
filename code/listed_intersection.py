"""#482 item 1: intersect the repositories named in [10, 53] with the census.

[53] MalHug (Zhao et al., ASE'24): the 91 model ids in malhug_result_info.csv,
github.com/security-pride/MalHug, transcribed to eval/results/listed_repos_malhug.txt.
[10] JFrog (Cohen, Feb 2024): the four repositories the post names.
Reads census.json and removals_full.json; matching is case-insensitive.
The hub-wide check (base_model:<id> filter, 31 Oct 2026) is recorded in
eval/results/listed_repos_hub_children.json.

Run from the repository root:
  python3 -I code/listed_intersection.py
"""
import json
import os

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "results")
JFROG = ["baller423/goober2", "star23/baller13", "star23/baller8", "MustEr/m3e_biased"]

malhug = [l.strip() for l in open(os.path.join(HERE, "listed_repos_malhug.txt")) if l.strip()]
names = sorted(set(malhug) | set(JFROG), key=str.lower)
rows = json.load(open(os.path.join(HERE, "census.json")))["rows"]
probes = json.load(open(os.path.join(HERE, "removals_full.json")))

in_census = {r["model_id"].lower() for r in rows}
declared = {}
for r in rows:
    for p in r.get("declared_parents") or []:
        declared.setdefault(p.lower(), []).append(r["model_id"])
probed = {x["id"].lower() for x in probes["results"]}
orphans = {k.lower() for k in probes["orphan_children"]}

lower = [n.lower() for n in names]
print(f"listed model repositories: {len(names)} (MalHug {len(malhug)}, JFrog {len(JFROG)}, overlap {len(set(malhug) & set(JFROG))})")
print("declared parent of a census model:", sum(n in declared for n in lower))
print("among probed parents:", sum(n in probed for n in lower))
print("vanished with orphaned derivatives:", sum(n in orphans for n in lower))
print("served in the census themselves:", sorted(n for n in names if n.lower() in in_census))
