"""Derivation closure and revocation propagation for a model distribution graph.

A takedown removes one artifact. What must actually stop being served is its
*derivative closure*: every fine-tune, adapter, merge, quantization and mirror
that carries the retracted material forward. Whether a revocation reaches that
closure depends entirely on whether the closure can be enumerated, and this
module is where that question is decided.

Two ways to enumerate it:

  metadata  -- follow self-reported parent links. Cheap, and an uploader who
               simply omits the field disappears from the graph.
  fingerprint -- recover parentage from the weights. Costs a comparison per
               candidate pair, and an uploader cannot opt out by staying quiet.

The gap between the two under adversarial omission is what
experiments.py measures, and it is the evidence for building the graph from
fingerprints rather than from declarations.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Iterator, Optional


class Op(Enum):
    """How a derivative was produced. Determines fingerprint detectability."""

    FINETUNE = "finetune"
    LORA = "lora"
    MERGE = "merge"
    QUANTIZE = "quantize"
    DISTILL = "distill"
    MIRROR = "mirror"


# How much of the parent's weight signal survives each operation. Distillation
# is the honest hard case: it transfers behaviour without copying weights, so
# weight fingerprinting genuinely cannot see through it, and the closure has a
# real blind spot that no amount of engineering closes.
SIGNAL_RETAINED: dict[Op, float] = {
    Op.MIRROR: 1.00,
    Op.QUANTIZE: 0.95,
    Op.LORA: 0.90,
    Op.FINETUNE: 0.75,
    Op.MERGE: 0.50,
    Op.DISTILL: 0.05,
}


@dataclass
class Artifact:
    id: str
    # What the uploader declared. None means no lineage was stated at all.
    declared_parents: tuple[str, ...] = ()
    # Ground truth, known here by construction and in the wild only via
    # fingerprinting. Never used by the metadata closure.
    true_parents: tuple[str, ...] = ()
    op: Optional[Op] = None
    downloads: int = 0
    present: bool = True


@dataclass
class Graph:
    artifacts: dict[str, Artifact] = field(default_factory=dict)

    def add(self, a: Artifact) -> Artifact:
        if a.id in self.artifacts:
            raise ValueError(f"duplicate artifact id {a.id!r}")
        self.artifacts[a.id] = a
        return a

    def __len__(self) -> int:
        return len(self.artifacts)

    def __iter__(self) -> Iterator[Artifact]:
        return iter(self.artifacts.values())

    # -- child indexes, one per enumeration strategy ----------------------

    def _children(self, declared: bool) -> dict[str, list[str]]:
        idx: dict[str, list[str]] = {}
        for a in self.artifacts.values():
            parents = a.declared_parents if declared else a.true_parents
            for p in parents:
                idx.setdefault(p, []).append(a.id)
        return idx

    def closure(self, root: str, *, declared: bool, detectable_only: bool = False,
                threshold: float = 0.0) -> set[str]:
        """Every artifact reachable from `root` by derivation.

        `declared=True` follows self-reported lineage; `declared=False` follows
        ground truth, which is what a perfect fingerprinter would recover.

        With `detectable_only`, an edge is traversed only if the operation
        retains at least `threshold` of the parent's weight signal. This models
        a real fingerprinter rather than an oracle: distillation falls below any
        useful threshold, so the closure it recovers genuinely stops there.
        """
        if root not in self.artifacts:
            raise KeyError(root)
        idx = self._children(declared)
        seen: set[str] = set()
        q = deque([root])
        while q:
            cur = q.popleft()
            for child_id in idx.get(cur, ()):
                if child_id in seen:
                    continue
                if detectable_only:
                    child = self.artifacts[child_id]
                    if SIGNAL_RETAINED.get(child.op, 0.0) < threshold:
                        continue
                seen.add(child_id)
                q.append(child_id)
        return seen


@dataclass
class Coverage:
    """How much of a revocation's true closure a strategy actually reached."""

    strategy: str
    true_closure: int
    reached: int
    missed: int
    recall: float
    downloads_missed: int
    # Over-revocation. A closure that refuses artifacts it should not is a
    # utility cost paid by every downstream consumer, and the paper reports it
    # jointly with recall. Both are 0 and 1.0 unless the generator was given a
    # spurious-edge process (experiments.py, `false_edge_rate`), because a graph
    # with only missing edges cannot manufacture a false revocation.
    false_positives: int = 0
    precision: float = 1.0

    @property
    def escaped_fraction(self) -> float:
        return 0.0 if self.true_closure == 0 else self.missed / self.true_closure


def evaluate(graph: Graph, root: str, *, threshold: float = 0.3) -> list[Coverage]:
    """Compare enumeration strategies against ground truth for one takedown.

    A note on what this can and cannot show. The fingerprint strategy resolves
    lineage from `true_parents` and never reads `declared_parents`, so it is
    immune to declaration omission BY CONSTRUCTION. That immunity is the design
    rationale for using weights rather than declarations; it is not an
    experimental finding, and the paper must not present it as one. What is
    genuinely measurable here is where each strategy loses coverage for reasons
    other than omission -- operations that carry no weight signal, for
    fingerprinting -- and, once a spurious-edge process exists, the precision
    each strategy pays for its recall.
    """
    truth = graph.closure(root, declared=False)
    results = []
    for name, kwargs in (
        ("metadata", dict(declared=True)),
        ("fingerprint", dict(declared=False, detectable_only=True, threshold=threshold)),
        ("oracle", dict(declared=False)),
    ):
        reached = graph.closure(root, **kwargs)
        hit = reached & truth
        missed = truth - reached
        false_pos = reached - truth
        results.append(
            Coverage(
                strategy=name,
                true_closure=len(truth),
                reached=len(hit),
                missed=len(missed),
                recall=(len(hit) / len(truth)) if truth else 1.0,
                downloads_missed=sum(graph.artifacts[m].downloads for m in missed),
                false_positives=len(false_pos),
                precision=(len(hit) / len(reached)) if reached else 1.0,
            )
        )
    return results


# ------------------------------------------------- removal-event classification

class Event(Enum):
    """What a disappearance from the index actually was.

    Conflating these is the fatal methodological error: a rename looks exactly
    like a deletion in a crawl diff, and counting renames as takedowns would
    inflate every headline number in the paper.
    """

    DELETED = "deleted"
    RENAMED = "renamed"
    PRIVATED = "privated"
    UNKNOWN = "unknown"


@dataclass
class Sighting:
    """One artifact as one crawl saw it."""

    artifact_id: str
    content_hash: Optional[str]
    listed: bool
    fetchable: bool


def classify(before: Sighting, after: dict[str, Sighting]) -> Event:
    """Classify a disappearance, using content hashes to catch renames.

    An artifact that vanished from the index but whose content hash reappears
    under a different id was renamed, not removed. One that is delisted yet
    still fetchable was made private or is still reachable by hash -- which is
    itself a finding, since a delisted-but-fetchable artifact has not actually
    been withdrawn from anyone able to address it directly.
    """
    still = after.get(before.artifact_id)
    if still is not None and still.listed:
        return Event.UNKNOWN  # did not disappear
    if before.content_hash is not None:
        for other in after.values():
            if other.artifact_id != before.artifact_id and other.content_hash == before.content_hash:
                return Event.RENAMED
    if still is not None and still.fetchable and not still.listed:
        return Event.PRIVATED
    if still is None or not still.fetchable:
        return Event.DELETED
    return Event.UNKNOWN
