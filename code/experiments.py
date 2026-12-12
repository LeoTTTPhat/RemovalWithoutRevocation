"""Closure-coverage validation for Removal Without Revocation.

IMPORTANT -- what these numbers are and are not.

These are results on SYNTHETIC derivation graphs whose ground truth is known by
construction. They validate the closure algorithms and quantify how each
enumeration strategy degrades as uploaders omit lineage. They are NOT a
measurement of any real ecosystem, and the paper must never present them as one.

The corresponding real measurement -- how much lineage is actually omitted on a
live hub, and what fraction of a real takedown's closure escapes -- requires the
crawl, and the tables it will fill are marked pending until it lands.

What is genuinely established here: the metadata closure degrades geometrically
in the omission rate --- the recall series is fit by (1-omega)^d at an effective
depth near four, because a traversal must survive omission at every hop --- while
the fingerprint closure is unaffected by omission and
degrades only at operations that do not carry weight signal. That is a property
of the algorithms, it holds independently of what the real omission rate turns
out to be, and it is the evidence for building the graph from fingerprints.

Run: python3 experiments.py --out ../out/tables --results ../eval/results
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from closure import (
    SIGNAL_RETAINED,
    Artifact,
    Event,
    Graph,
    Op,
    Sighting,
    classify,
    evaluate,
)

SEED = 20270126
FINGERPRINT_THRESHOLD = 0.3

# Rough shape of a derivation tree under a popular base model: mostly cheap
# derivations, a long tail of expensive ones. Distillation is rare and is the
# operation no fingerprinter can follow.
OP_MIX = [
    (Op.QUANTIZE, 0.34),
    (Op.FINETUNE, 0.26),
    (Op.LORA, 0.20),
    (Op.MERGE, 0.10),
    (Op.MIRROR, 0.07),
    (Op.DISTILL, 0.03),
]


def build_graph(n: int, omission_rate: float, rng: random.Random,
                false_edge_rate: float = 0.0) -> tuple[Graph, list[tuple]]:
    """A derivation tree in which some uploaders omit or misstate their lineage.

    `omission_rate` is the probability that a derivative declares no parent.
    `false_edge_rate` is the probability that it declares the wrong one --- an
    edge present in the graph and absent from the truth. That is not a
    hypothetical: the measurement in this paper finds uploaders declaring family
    shorthands, and a shorthand that happens to collide with a real repository
    is exactly this. Ground truth is recorded regardless, so the metadata and
    fingerprint strategies can be scored against the same answer.

    Returns the graph and the list of injected (child, wrong parent) edges, so
    over-revocation can be attributed to its cause rather than inferred.
    """
    g = Graph()
    root = g.add(Artifact(id="base", downloads=rng.randint(10_000, 100_000)))
    ids = [root.id]
    false_edges: list[tuple] = []
    for i in range(1, n):
        parent = rng.choice(ids)
        op = rng.choices([o for o, _ in OP_MIX], weights=[w for _, w in OP_MIX])[0]
        parents = (parent,)
        # Merges take a second parent, which is why a merge can pull retracted
        # material into a subtree that never descended from the root.
        if op is Op.MERGE and len(ids) > 1:
            other = rng.choice([x for x in ids if x != parent])
            parents = (parent, other)
        declared = () if rng.random() < omission_rate else parents
        # A misdeclaration substitutes rather than adds: the uploader wrote one
        # name and it was the wrong one. Drawn from earlier ids so the declared
        # relation stays acyclic and the traversal terminates.
        if declared and rng.random() < false_edge_rate:
            wrong = [x for x in ids if x not in parents]
            if wrong:
                w = rng.choice(wrong)
                declared = (w,) + declared[1:]
                false_edges.append((f"a{i}", w))
        g.add(
            Artifact(
                id=f"a{i}",
                declared_parents=declared,
                true_parents=parents,
                op=op,
                downloads=int(rng.paretovariate(1.4) * 100),
            )
        )
        ids.append(f"a{i}")
    return g, false_edges


# ------------------------------------------------------------- experiments

@dataclass
class CoverageRow:
    omission_rate: float
    strategy: str
    true_closure: float
    recall: float
    escaped: float
    downloads_missed: float


def c1_coverage_vs_omission(
    rates=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7),
    n: int = 400,
    trials: int = 40,
) -> list[CoverageRow]:
    """Closure recall as a function of how many uploaders omit lineage."""
    rows = []
    for rate in rates:
        acc: dict[str, list[list[float]]] = {}
        for t in range(trials):
            rng = random.Random(SEED + t)
            g, _ = build_graph(n, rate, rng)
            for cov in evaluate(g, "base", threshold=FINGERPRINT_THRESHOLD):
                acc.setdefault(cov.strategy, []).append(
                    [cov.true_closure, cov.recall, cov.escaped_fraction, cov.downloads_missed]
                )
        for strategy, vals in acc.items():
            m = [sum(col) / len(col) for col in zip(*vals)]
            rows.append(
                CoverageRow(
                    omission_rate=rate,
                    strategy=strategy,
                    true_closure=m[0],
                    recall=m[1],
                    escaped=m[2],
                    downloads_missed=m[3],
                )
            )
    return rows


@dataclass
class DepthRow:
    depth: int
    metadata_recall: float
    fingerprint_recall: float


def c2_recall_by_depth(omission_rate: float = 0.3, n: int = 400, trials: int = 40) -> list[DepthRow]:
    """Recall as a function of derivation depth.

    Omission compounds: a metadata closure stops at the first silent node, so
    every descendant beyond it is lost regardless of what it declared. This is
    the mechanism behind the half-life reported for voluntary signals, and it is
    why the metadata strategy cannot be fixed by better compliance downstream.
    """
    by_depth: dict[int, list[tuple[float, float]]] = {}
    for t in range(trials):
        rng = random.Random(SEED + t)
        g, _ = build_graph(n, omission_rate, rng)
        # Depth from the root along true lineage.
        depth: dict[str, int] = {"base": 0}
        for a in g:
            if a.id == "base":
                continue
            chain, cur = 0, a
            while cur.true_parents:
                cur = g.artifacts[cur.true_parents[0]]
                chain += 1
                if chain > n:
                    break
            depth[a.id] = chain
        meta = g.closure("base", declared=True)
        fp = g.closure("base", declared=False, detectable_only=True,
                       threshold=FINGERPRINT_THRESHOLD)
        truth = g.closure("base", declared=False)
        for d in range(1, 7):
            at_d = {i for i in truth if depth.get(i) == d}
            if not at_d:
                continue
            by_depth.setdefault(d, []).append(
                (len(at_d & meta) / len(at_d), len(at_d & fp) / len(at_d))
            )
    rows = []
    for d in sorted(by_depth):
        vals = by_depth[d]
        rows.append(
            DepthRow(
                depth=d,
                metadata_recall=sum(v[0] for v in vals) / len(vals),
                fingerprint_recall=sum(v[1] for v in vals) / len(vals),
            )
        )
    return rows


@dataclass
class OverRevocationRow:
    false_edge_rate: float
    precision: float
    recall: float
    false_positives: float
    amplification: float
    worst_single_edge: float


def c4_over_revocation(
    rates=(0.0, 0.01, 0.02, 0.05, 0.10),
    omission_rate: float = 0.3,
    n: int = 400,
    trials: int = 40,
) -> list[OverRevocationRow]:
    """What a wrong edge costs, which root-anchoring makes more than one refusal.

    The client refuses an artifact when a revoked root is its ancestor, so a
    single wrong edge does not cost one false refusal --- it costs the whole
    subtree hanging below the child that misdeclared. `amplification` is that
    ratio: artifacts falsely revoked per wrong edge, averaged over the wrong
    edges that a revocation of the true root actually reaches.

    Only the declared relation is perturbed here. That is not a claim that
    fingerprinting cannot manufacture edges --- it can, which is what tau
    calibrates --- but a detector false positive and a misdeclaration are the
    same object to the enumerator, so the amplification measured here is the
    cost of either.

    Roots are drawn from the interior rather than from `base`. Everything
    descends from `base` by construction, so its true closure is the whole
    graph and no reachable artifact can be a false positive: revoking the
    universe has perfect precision and measures nothing.
    """
    rows = []
    for rate in rates:
        prec, rec, fps, amps, worst = [], [], [], [], []
        for t in range(trials):
            rng = random.Random(SEED + t)
            g, false_edges = build_graph(n, omission_rate, rng,
                                         false_edge_rate=rate)
            roots = [a.id for a in g
                     if a.id != "base" and len(g.closure(a.id, declared=False)) >= 5]
            for root in roots[:20]:
                truth = g.closure(root, declared=False)
                reached = g.closure(root, declared=True)
                hit, fp = reached & truth, reached - truth
                prec.append(len(hit) / len(reached) if reached else 1.0)
                rec.append(len(hit) / len(truth) if truth else 1.0)
                fps.append(len(fp))
                # Attribute the over-revocation to the edges that caused it: a
                # wrong edge fires only when its declared parent is reached.
                fired = [c for c, w in false_edges
                         if w in reached or w == root]
                if fired:
                    cost = [len({c} | g.closure(c, declared=True)) for c in fired]
                    amps.append(sum(cost) / len(cost))
                    worst.append(max(cost))
        rows.append(OverRevocationRow(
            false_edge_rate=rate,
            precision=sum(prec) / len(prec),
            recall=sum(rec) / len(rec),
            false_positives=sum(fps) / len(fps),
            amplification=(sum(amps) / len(amps)) if amps else 0.0,
            worst_single_edge=(max(worst) if worst else 0.0),
        ))
    return rows


@dataclass
class ClassifierRow:
    truth: str
    n: int
    correct: int
    accuracy: float


def c3_removal_classifier(n_each: int = 500) -> list[ClassifierRow]:
    """Can a crawl diff tell a takedown from a rename or a privatisation?

    Misclassifying a rename as a takedown would inflate every headline number,
    so the classifier is scored against constructed ground truth before it is
    ever pointed at real crawl data.
    """
    rng = random.Random(SEED)
    tally: dict[str, list[int]] = {e.value: [0, 0] for e in Event if e is not Event.UNKNOWN}

    for i in range(n_each):
        h = f"h{i}"
        before = Sighting(f"m{i}", h, listed=True, fetchable=True)

        # Deleted: gone from the index and no longer fetchable.
        after = {}
        tally["deleted"][0] += 1
        tally["deleted"][1] += classify(before, after) is Event.DELETED

        # Renamed: same content under a new id.
        after = {f"n{i}": Sighting(f"n{i}", h, listed=True, fetchable=True)}
        tally["renamed"][0] += 1
        tally["renamed"][1] += classify(before, after) is Event.RENAMED

        # Privated: delisted but still fetchable by whoever can address it.
        after = {f"m{i}": Sighting(f"m{i}", h, listed=False, fetchable=True)}
        tally["privated"][0] += 1
        tally["privated"][1] += classify(before, after) is Event.PRIVATED

    return [
        ClassifierRow(truth=k, n=v[0], correct=v[1], accuracy=v[1] / v[0])
        for k, v in sorted(tally.items())
    ]


# ------------------------------------------------------------ LaTeX output

def table_coverage(rows: list[CoverageRow], depth: list[DepthRow]) -> str:
    """Both synthetic sweeps in one float.

    They were two tables and three captions. The fingerprint column of the
    omission sweep is constant by construction -- that arm never reads a
    declaration -- so printing it six times spent a third of a page restating
    the design rather than measuring anything. It is a sentence in the caption
    now, and the depth sweep shares the float.
    """
    order = {"metadata": 0, "fingerprint": 1, "oracle": 2}
    cov = []
    for rate in sorted({r.omission_rate for r in rows}):
        at = [r for r in rows if r.omission_rate == rate]
        meta = next(r for r in at if r.strategy == "metadata")
        cov.append((f"{rate * 100:.0f}\\%", f"{meta.recall:.2f}",
                    f"{meta.escaped:.2f}"))
    dep = [(str(r.depth), f"{r.metadata_recall:.2f}",
            f"{r.fingerprint_recall:.2f}") for r in depth]
    # Constant in expectation, not in the sample: this arm never reads a
    # declaration, so omission cannot move it, but 40 graphs per rate leave
    # visible noise. Quoting one row and calling the column flat invited a
    # reader to compare it against a macro emitted from a different row.
    fps = [r.recall for r in rows if r.strategy == "fingerprint"]
    fp_lo, fp_hi = min(fps), max(fps)
    body = "\n".join(
        f"    {a[0]} & {a[1]} & {a[2]} & {b[0]} & {b[1]} & {b[2]} \\\\"
        for a, b in zip(cov, dep))
    return f"""% GENERATED by code/experiments.py -- do not edit by hand.
% SYNTHETIC GRAPHS. Validates the algorithms; not a measurement of any ecosystem.
\\begin{{table}}[t]
  \\centering
  \\tabsize
  \\caption{{Closure recall on synthetic graphs with ground truth, over 40
  graphs of 400 artifacts. \\emph{{Left}}: by omission. \\emph{{Right}}: by depth.
  \\emph{{Not measurements of a live ecosystem}} (\\Cref{{app:synthetic}}).}}
  \\label{{tab:closure-coverage}}
  \\begin{{tabular}}{{lrr@{{\\hspace{{1.2em}}}}rrr}}
    \\toprule
    \\multicolumn{{3}}{{c}}{{Metadata vs.\\ omission}} & \\multicolumn{{3}}{{c}}{{Recall vs.\\ depth}} \\\\
    \\cmidrule(lr){{1-3}}\\cmidrule(lr){{4-6}}
    Omission & Recall & Escaped & Depth & Meta. & Fing. \\\\
    \\midrule
{body}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}
"""


def _eff_depth(coverage) -> float:
    """Exponent d for which the metadata recall series matches (1-omega)^d.

    A traversal survives a hop only if that hop declared, so recall is
    multiplicative in the omission rate rather than additive, and d is the mean
    number of hops it must survive. We fit rather than derive it because the
    generator's depth distribution, not any closed form, decides the value.
    """
    import math
    pts = [(r.omission_rate, r.recall) for r in coverage
           if r.strategy == "metadata" and 0 < r.omission_rate < 1 and r.recall > 0]
    if not pts:
        return 0.0
    return sum(math.log(rec) / math.log(1 - w) for w, rec in pts) / len(pts)


def macros(coverage, depth, classifier, overrev) -> str:
    m30 = next(r for r in coverage if r.omission_rate == 0.3 and r.strategy == "metadata")
    f30 = next(r for r in coverage if r.omission_rate == 0.3 and r.strategy == "fingerprint")
    f0 = next(r for r in coverage if r.omission_rate == 0.0 and r.strategy == "fingerprint")
    d5 = next((r for r in depth if r.depth == 5), depth[-1])
    o0 = next(r for r in overrev if r.false_edge_rate == 0.0)
    o1 = next(r for r in overrev if r.false_edge_rate == 0.01)
    oT = max(overrev, key=lambda r: r.false_edge_rate)
    return f"""% GENERATED by code/experiments.py -- do not edit by hand.
\\newcommand{{\\overRevRateOne}}{{{o1.false_edge_rate * 100:.0f}\\%}}
\\newcommand{{\\overRevRateTop}}{{{oT.false_edge_rate * 100:.0f}\\%}}
\\newcommand{{\\overRevFPOne}}{{{(1 - o1.precision) * 100:.1f}\\%}}
\\newcommand{{\\overRevFPTop}}{{{(1 - oT.precision) * 100:.0f}\\%}}
\\newcommand{{\\overRevAmp}}{{{max(r.amplification for r in overrev):.1f}}}
\\newcommand{{\\overRevWorst}}{{{max(r.worst_single_edge for r in overrev):.0f}}}
\\newcommand{{\\overRevRecallClean}}{{{o0.recall:.2f}}}
\\newcommand{{\\overRevRecallTop}}{{{oT.recall:.2f}}}
\\newcommand{{\\metaRecallThirty}}{{{m30.recall:.2f}}}
\\newcommand{{\\metaEscapedThirty}}{{{m30.escaped * 100:.0f}\\%}}
\\newcommand{{\\fpRecallThirty}}{{{f30.recall:.2f}}}
\\newcommand{{\\fpEscapedThirty}}{{{f30.escaped * 100:.0f}\\%}}
\\newcommand{{\\fpEscapedZero}}{{{f0.escaped * 100:.0f}\\%}}
\\newcommand{{\\fpRecallLo}}{{{min(r.recall for r in coverage if r.strategy == "fingerprint"):.2f}}}
\\newcommand{{\\fpRecallHi}}{{{max(r.recall for r in coverage if r.strategy == "fingerprint"):.2f}}}
\\newcommand{{\\depthFive}}{{{d5.depth}}}
\\newcommand{{\\metaRecallDepthFive}}{{{d5.metadata_recall:.2f}}}
\\newcommand{{\\fpRecallDepthFive}}{{{d5.fingerprint_recall:.2f}}}
\\newcommand{{\\classifierAccuracy}}{{{min(r.accuracy for r in classifier):.3f}}}
\\newcommand{{\\metaEffectiveDepth}}{{{_eff_depth(coverage):.1f}}}
"""


# ------------------------------------------------------------------ driver

def provenance() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        commit = "not a git repository"
    return {
        "commit": commit,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": SEED,
        "fingerprint_threshold": FINGERPRINT_THRESHOLD,
        "signal_retained": {o.value: v for o, v in SIGNAL_RETAINED.items()},
        "note": "synthetic graphs; validates algorithms, not an ecosystem measurement",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("../out/tables"))
    ap.add_argument("--results", type=Path, default=Path("../eval/results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)

    coverage = c1_coverage_vs_omission()
    depth = c2_recall_by_depth()
    classifier = c3_removal_classifier()
    overrev = c4_over_revocation()

    for name, text in {
        "closure-coverage.tex": table_coverage(coverage, depth),
        "macros.tex": macros(coverage, depth, classifier, overrev),
    }.items():
        (args.out / name).write_text(text)

    (args.results / "closure.json").write_text(
        json.dumps(
            {
                "provenance": provenance(),
                "c1_coverage": [asdict(r) for r in coverage],
                "c2_depth": [asdict(r) for r in depth],
                "c3_classifier": [asdict(r) for r in classifier],
                "c4_over_revocation": [asdict(r) for r in overrev],
            },
            indent=2,
        )
    )

    print("C1 closure recall vs lineage omission (synthetic)")
    print(f"   {'omit':>6} {'meta recall':>12} {'meta escaped':>13} "
          f"{'fp recall':>10} {'fp escaped':>11}")
    for rate in sorted({r.omission_rate for r in coverage}):
        m = next(r for r in coverage if r.omission_rate == rate and r.strategy == "metadata")
        f = next(r for r in coverage if r.omission_rate == rate and r.strategy == "fingerprint")
        print(f"   {rate:>6.0%} {m.recall:>12.2f} {m.escaped:>13.2f} "
              f"{f.recall:>10.2f} {f.escaped:>11.2f}")

    print("\nC2 recall by derivation depth (30% omission)")
    for r in depth:
        print(f"   depth {r.depth}  metadata {r.metadata_recall:.2f}  "
              f"fingerprint {r.fingerprint_recall:.2f}")

    print("\nC3 removal-event classifier")
    for r in classifier:
        print(f"   {r.truth:9s} {r.correct}/{r.n}  accuracy {r.accuracy:.3f}")

    print("\nC4 over-revocation vs misdeclared edges (30% omission)")
    print(f"   {'rate':>6} {'precision':>10} {'recall':>7} {'FP/root':>8} "
          f"{'amplif':>7} {'worst':>6}")
    for r in overrev:
        print(f"   {r.false_edge_rate:>6.0%} {r.precision:>10.3f} "
              f"{r.recall:>7.2f} {r.false_positives:>8.2f} "
              f"{r.amplification:>7.2f} {r.worst_single_edge:>6.0f}")

    print(f"\nwrote 4 table files to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
