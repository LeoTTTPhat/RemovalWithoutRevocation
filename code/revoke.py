"""Revoke: the missing distribution-layer plumbing, implemented.

Previously specified and not built. The cryptography is deliberately
unambitious -- an append-only Merkle log with inclusion and consistency proofs,
signed removal statements, and a client that checks before it loads. What is new
is the *object* being logged: a removal whose semantics are closure
reachability rather than single-artifact identity, evaluated against a signed
graph snapshot at verification time rather than at issue time.

The design decision that matters is where the closure is computed. The obvious
choice -- the issuer enumerates C(r) and lists it in the statement -- is the
broken one, because the issuer's view of the closure is exactly the
declaration-based view whose limits the measurement quantifies, and listing it
freezes that view at issue time. Revocation here is root-anchored: the statement
names r alone, and the enforcement predicate is that artifact a is revoked if
any revoked root is an ancestor of a in graph snapshot S. Because the closure is
evaluated against the snapshot in force at verification time, any later
improvement to the graph retroactively widens every revocation ever issued, with
no statement reissued and no coordination with the issuer.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from collections import deque
from dataclasses import dataclass, asdict, field
from typing import Iterable, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey,
)

# RFC 6962 domain separation: leaves and internal nodes must not be confusable.
LEAF, NODE = b"\x00", b"\x01"


def _h(*parts: bytes) -> bytes:
    d = hashlib.sha256()
    for p in parts:
        d.update(p)
    return d.digest()


def _canon(obj: dict) -> bytes:
    """Deterministic encoding, so a signature covers a value and not a layout."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def leaf_hash(data: bytes) -> bytes:
    return _h(LEAF, data)


def node_hash(l: bytes, r: bytes) -> bytes:
    return _h(NODE, l, r)


# ------------------------------------------------------------ the merkle log


class MerkleLog:
    """Append-only log with inclusion and consistency proofs.

    A hub that fails to publish a removal it performed, or attempts to withdraw
    a published statement, is detectable by an independent monitor: the first by
    absence from the log, the second because no consistency proof exists between
    the old tree head and the new one.
    """

    def __init__(self) -> None:
        self.leaves: list[bytes] = []

    def __len__(self) -> int:
        return len(self.leaves)

    def append(self, data: bytes) -> int:
        self.leaves.append(leaf_hash(data))
        return len(self.leaves) - 1

    @staticmethod
    def _root(hashes: list[bytes]) -> bytes:
        if not hashes:
            return _h(b"")
        level = list(hashes)
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level) - 1, 2):
                nxt.append(node_hash(level[i], level[i + 1]))
            if len(level) % 2:
                nxt.append(level[-1])
            level = nxt
        return level[0]

    def root(self, size: Optional[int] = None) -> bytes:
        n = len(self.leaves) if size is None else size
        return self._root(self.leaves[:n])

    def inclusion_proof(self, index: int, size: Optional[int] = None) -> list:
        n = len(self.leaves) if size is None else size
        if not 0 <= index < n:
            raise IndexError("leaf outside tree")
        proof, level, idx = [], self.leaves[:n], index
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level) - 1, 2):
                if i == idx - (idx % 2):
                    sib = level[i + 1] if idx % 2 == 0 else level[i]
                    proof.append((sib, idx % 2 == 0))
                nxt.append(node_hash(level[i], level[i + 1]))
            if len(level) % 2:
                if idx == len(level) - 1:
                    pass                      # carried up unpaired
                nxt.append(level[-1])
            idx //= 2
            level = nxt
        return proof

    @staticmethod
    def verify_inclusion(leaf: bytes, index: int, proof: list, root: bytes,
                         size: int) -> bool:
        """Verify that `leaf` sits at `index` in a tree of `size` under `root`.

        The direction of each step is recomputed from `(index, size)` rather
        than read off the proof. Taking it from the proof leaves `index`
        unchecked: a proof for one leaf then verifies under any claimed
        position, so a caller that has fetched its proof out of band --- the
        deployment path this class documents --- can be told the wrong position
        for a genuinely logged entry. That matters wherever position carries
        meaning, and here it carries monotonicity: `ingest_snapshot` refuses a
        snapshot at or below the position it already holds, which an unbound
        index would let a replayed predecessor step over.
        """
        if size <= 0 or not 0 <= index < size:
            return False
        cur, idx, n, k = leaf, index, size, 0
        while n > 1:
            # An odd level carries its last node up unpaired, so that step
            # consumes no proof node; `inclusion_proof` builds it the same way.
            if not (n % 2 and idx == n - 1):
                if k >= len(proof):
                    return False
                sib, is_left = proof[k]
                k += 1
                if is_left != (idx % 2 == 0):
                    return False
                cur = node_hash(cur, sib) if is_left else node_hash(sib, cur)
            idx //= 2
            n = (n + 1) // 2
        return k == len(proof) and cur == root

    @classmethod
    def _subproof(cls, m: int, leaves: list[bytes], b: bool) -> list:
        """RFC 6962 SUBPROOF: the nodes a verifier needs and cannot derive."""
        n = len(leaves)
        if m == n:
            return [] if b else [cls._root(leaves)]
        k = 1
        while k * 2 < n:
            k *= 2
        if m <= k:
            return cls._subproof(m, leaves[:k], b) + [cls._root(leaves[k:])]
        return cls._subproof(m - k, leaves[k:], False) + [cls._root(leaves[:k])]

    def consistency_proof(self, old_size: int,
                          size: Optional[int] = None) -> list:
        """Proof that the tree of `old_size` is a prefix of the tree of `size`.

        The point of a proof rather than a recomputation is that the verifier
        does not hold the log. A client that must fetch every leaf to check an
        append-only property has no append-only property worth the name: it is
        trusting the server for the bytes it then checks against itself.
        """
        n = len(self.leaves) if size is None else size
        if not 0 <= old_size <= n:
            raise ValueError("old_size outside tree")
        if old_size == 0 or old_size == n:
            return []
        return self._subproof(old_size, self.leaves[:n], True)

    @staticmethod
    def verify_consistency(old_size: int, new_size: int, old_root: bytes,
                           new_root: bytes, proof: list) -> bool:
        """RFC 6962 consistency verification, holding neither tree."""
        if old_size > new_size:
            return False
        if old_size == new_size:
            return not proof and old_root == new_root
        if old_size == 0:
            return not proof
        node, last = old_size - 1, new_size - 1
        while node % 2:
            node //= 2
            last //= 2
        it = iter(proof)
        try:
            old_hash = next(it) if node else old_root
            new_hash = old_hash
            while node:
                if node % 2:
                    sib = next(it)
                    old_hash = node_hash(sib, old_hash)
                    new_hash = node_hash(sib, new_hash)
                elif node < last:
                    new_hash = node_hash(new_hash, next(it))
                node //= 2
                last //= 2
            while last:
                new_hash = node_hash(new_hash, next(it))
                last //= 2
        except StopIteration:
            return False
        if next(it, None) is not None:
            return False                      # proof longer than required
        return old_hash == old_root and new_hash == new_root


# ---------------------------------------------------------- signed statements


@dataclass(frozen=True)
class RemovalStatement:
    """Binds an artifact, its known revisions, a content digest, and a reason.

    The reason class is coarse deliberately: a fine-grained reason field leaks
    information about the reporter.
    """

    artifact: str
    revisions: tuple
    content_digest: str
    reason_class: str                 # "malware" | "rights" | "policy"
    issuer: str
    timestamp: float

    def encode(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True).encode()


@dataclass(frozen=True)
class RetirementStatement:
    """Withdraws one removal statement, named by its log index.

    Reinstatement is a new log entry rather than an edit: the removal stays in
    the log, and the client enforces only the removals no retirement has
    withdrawn. Citing the index rather than the artifact withdraws exactly one
    statement, so it cannot undo a later removal of the same artifact.
    """

    kind: str                         # always "retirement"
    retires_index: int
    artifact: str
    issuer: str
    timestamp: float

    def encode(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True).encode()


@dataclass(frozen=True)
class GraphSnapshot:
    """A signed, logged view of the derivation graph.

    Its *contents* are only as good as the fingerprinting that produced them --
    the one trusted component whose correctness is empirical rather than
    cryptographic.
    """

    snapshot_id: str
    parents: dict                     # child -> [parents]
    built_utc: float

    def digest(self) -> bytes:
        return _h(json.dumps(
            {"id": self.snapshot_id,
             "parents": {k: sorted(v) for k, v in sorted(self.parents.items())},
             "built": self.built_utc}, sort_keys=True).encode())


class Issuer:
    """The platform: the only party that can say it removed something."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._sk = Ed25519PrivateKey.generate()
        self.pub = self._sk.public_key()
        self.log = MerkleLog()
        self.statements: list[RemovalStatement] = []
        self.removal_index: dict[int, RemovalStatement] = {}
        self.snapshots: dict[str, GraphSnapshot] = {}

    def pub_bytes(self) -> bytes:
        return self.pub.public_bytes(serialization.Encoding.Raw,
                                     serialization.PublicFormat.Raw)

    def publish_removal(self, st: RemovalStatement) -> dict:
        body = st.encode()
        sig = self._sk.sign(body)
        idx = self.log.append(body)
        self.statements.append(st)
        self.removal_index[idx] = st
        # The statement travels as the signed bytes and nothing else. Shipping
        # a parsed copy beside them invites a reader to trust the copy, which
        # neither the signature nor the inclusion proof covers.
        return {"body": body, "sig": sig, "index": idx,
                "root": self.log.root(), "size": len(self.log)}

    def publish_retirement(self, st: RetirementStatement) -> dict:
        """Log a reinstatement as a new entry withdrawing one removal.

        Only a removal this issuer logged can be withdrawn, and only under the
        artifact it named, so a retirement cannot be aimed at the wrong entry.
        """
        target = self.removal_index.get(st.retires_index)
        if target is None or target.artifact != st.artifact:
            raise ValueError("a retirement must cite a logged removal of the "
                             "same artifact")
        body = st.encode()
        sig = self._sk.sign(body)
        idx = self.log.append(body)
        return {"body": body, "sig": sig, "index": idx,
                "root": self.log.root(), "size": len(self.log)}

    def publish_snapshot(self, snap: GraphSnapshot) -> dict:
        self.snapshots[snap.snapshot_id] = snap
        body = b"snapshot:" + snap.digest()
        sig = self._sk.sign(body)
        idx = self.log.append(body)
        return {"snapshot_id": snap.snapshot_id, "digest": snap.digest(),
                "sig": sig, "index": idx, "root": self.log.root(),
                "size": len(self.log)}

    def signed_tree_head(self, now: Optional[float] = None) -> dict:
        """Sign (size, root, timestamp).

        The timestamp is inside the signature because freshness is the one
        property a client cannot check for itself: an issuer that stops
        publishing is indistinguishable from a quiet week, and a withholding
        CDN can replay a valid head forever. Signing size and root alone lets
        that replay reset the client's clock, which silently disables the
        staleness escalation rather than triggering it.
        """
        size = len(self.log)
        root = self.log.root()
        ts = int((now if now is not None else time.time()) * 1000)
        body = (b"sth:" + struct.pack(">Q", size) + root
                + struct.pack(">Q", ts))
        return {"size": size, "root": root, "timestamp_ms": ts,
                "sig": self._sk.sign(body)}


# ------------------------------------------------------------------ the client


class RevocationClient:
    """Loader-side enforcement: check before bytes are fetched.

    Three keys are checked: the artifact against the ancestor predicate, the
    (artifact, revision) pair against revision-scoped statements, and the
    content digest of each fetched file against the digests named in removal
    statements. The second catches the case the graph is worst
    at -- a bit-identical re-upload under an unrelated identifier, which has no
    derivation edge at all and which no fingerprinter will attribute, because
    there is nothing to attribute, only an equality.
    """

    def __init__(self, issuer_pub: bytes, *, stale_after_s: float = 86400.0,
                 hard_fail_after_s: float = 604800.0,
                 clock_skew_s: float = 300.0,
                 snapshot_stale_after_s: float = 2592000.0,
                 fail_open: bool = True,
                 ancestor_cache_max: int = 1 << 20,
                 identity: str = "",
                 receipt_sk: Optional[Ed25519PrivateKey] = None,
                 descendant_policy: Optional[dict] = None) -> None:
        self.pub = Ed25519PublicKey.from_public_bytes(issuer_pub)
        self.stale_after_s = stale_after_s
        self.hard_fail_after_s = hard_fail_after_s
        self.clock_skew_s = clock_skew_s
        # The predicate reads the snapshot, not the log, so a fresh head over a
        # year-old graph is a stale answer the client would otherwise report as
        # clean -- the same bug class as taking freshness from receipt time.
        self.snapshot_stale_after_s = snapshot_stale_after_s
        self.fail_open = fail_open
        # A receipt is only attributable if it says who asserted it. Left to
        # default the key is ephemeral and the identity empty, which is fine
        # for a self-check and is not a statement a third party can rely on;
        # a deployment issuing receipts to others supplies both.
        self.identity = identity
        self._receipt_sk = receipt_sk or Ed25519PrivateKey.generate()
        self.receipt_pub = self._receipt_sk.public_key()
        self.roots: set[str] = set()
        # artifact -> the revisions named by a revision-scoped statement. An
        # artifact appears here or in `roots`, never both: naming revisions is
        # what distinguishes "this release was bad" from "this model is bad".
        self.revoked_revisions: dict[str, set] = {}
        self.digests: set[str] = set()
        self.snapshot: Optional[GraphSnapshot] = None
        self._snapshot_index: int = -1
        self._sth_time: float = 0.0
        self._sth_size: int = 0
        # The client's prior is the empty tree, not the empty string: an issuer
        # whose log is genuinely empty must be able to prove it.
        self._sth_root: bytes = _h(b"")
        self._sth_sig: bytes = b""
        self._sth_ts_ms: int = 0
        self._ancestor_cache: dict = {}
        self._cache_max = ancestor_cache_max
        # reason class -> "refuse" | "warn" | "flag", applied to descendants
        # only: the artifact itself, its revisions and its digest are refused
        # whatever the class. None keeps the original behaviour of refusing
        # every descendant, and a class the map does not name is refused.
        self.descendant_policy = descendant_policy
        # Every removal ingested, by log index, and the indices a retirement
        # has withdrawn. The enforced sets above hold the removals not
        # withdrawn, so the predicate reads the latest state of each removal.
        self._removals: dict[int, RemovalStatement] = {}
        self._retired: dict[int, str] = {}
        self._classes: dict[str, set] = {}

    # -- feed ----------------------------------------------------------

    def _in_accepted_tree(self, body: bytes, index: int,
                          log: MerkleLog, proof: Optional[list] = None) -> bool:
        """Is `body` at `index` inside the tree head this client accepted?

        The proof is checked against `_sth_root`, never against a root handed
        over with the statement. Verifying against the publisher's own root
        proves only that the publisher is self-consistent, which a split-view
        issuer serving a shadow log satisfies trivially; it is the binding to
        the gossiped head that makes the log an accountability mechanism rather
        than a data structure.

        `log` here is a proof *source*, standing in for CT's proof-by-hash
        endpoint, and the client touches nothing on it but `inclusion_proof`.
        The distinction matters for what the latency of \\S6.3 measures: the
        proof is generated locally inside the timed region and never fetched
        over a network, so the figure covers verification and generation and
        excludes transport. A caller that has already obtained a proof out of
        band passes it directly, which is the path a deployment would take.
        """
        if self._sth_size <= 0 or index < 0 or index >= self._sth_size:
            return False
        if proof is None:
            proof = log.inclusion_proof(index, self._sth_size)
        return MerkleLog.verify_inclusion(
            leaf_hash(body), index, proof, self._sth_root, self._sth_size)

    def ingest_removal(self, published: dict, log: MerkleLog,
                       proof: Optional[list] = None) -> bool:
        body, sig = published["body"], published["sig"]
        try:
            self.pub.verify(sig, body)
        except Exception:
            return False
        if not self._in_accepted_tree(body, published["index"], log, proof):
            return False
        # Parse the statement out of the signed bytes rather than trusting the
        # object delivered beside them. An adjacent field is covered by neither
        # the signature nor the inclusion proof, so a deliverer could leave
        # both intact and swap it, and the client would enforce a revocation
        # that never entered the log while suppressing the one that did.
        try:
            f = json.loads(body)
            st = RemovalStatement(
                artifact=f["artifact"], revisions=tuple(f["revisions"]),
                content_digest=f["content_digest"],
                reason_class=f["reason_class"], issuer=f["issuer"],
                timestamp=f["timestamp"])
        except Exception:
            return False
        idx = published["index"]
        self._removals[idx] = st
        # A retirement may arrive before the removal it withdraws, and arrival
        # order must not decide the outcome here either.
        if self._retired.get(idx) != st.artifact:
            self._apply(st)
        return True

    def _apply(self, st: RemovalStatement) -> None:
        # Whole-artifact revocation subsumes revision-scoped: an artifact lands
        # in `roots` or in `revoked_revisions`, never both. Order of arrival
        # must not decide the outcome, and the wider statement has to win in
        # both orders, or a late revision-scoped statement would narrow a
        # revocation already in force.
        if st.artifact in self.roots:
            pass
        elif st.revisions:
            self.revoked_revisions.setdefault(st.artifact, set()).update(
                str(r) for r in st.revisions)
        else:
            self.roots.add(st.artifact)
            self.revoked_revisions.pop(st.artifact, None)
        if st.content_digest:
            self.digests.add(st.content_digest)
        self._classes.setdefault(st.artifact, set()).add(st.reason_class)

    def ingest_retirement(self, published: dict, log: MerkleLog,
                          proof: Optional[list] = None) -> bool:
        """Withdraw one removal, named by its log index.

        Checked as a removal is: signature, inclusion in an accepted tree, and
        fields parsed from the signed bytes. It must sit after the entry it
        withdraws, and it withdraws that entry only if the artifacts agree.
        """
        body, sig = published["body"], published["sig"]
        try:
            self.pub.verify(sig, body)
        except Exception:
            return False
        if not self._in_accepted_tree(body, published["index"], log, proof):
            return False
        try:
            f = json.loads(body)
            if f["kind"] != "retirement":
                return False
            st = RetirementStatement(
                kind=f["kind"], retires_index=int(f["retires_index"]),
                artifact=f["artifact"], issuer=f["issuer"],
                timestamp=f["timestamp"])
        except Exception:
            return False
        if st.retires_index >= published["index"]:
            return False
        known = self._removals.get(st.retires_index)
        if known is not None and known.artifact != st.artifact:
            return False
        self._retired[st.retires_index] = st.artifact
        self._rebuild()
        return True

    def _rebuild(self) -> None:
        """Recompute the enforced sets from the removals still in force.

        Only a retirement calls this. Ingesting a removal stays incremental,
        because that is the path whose cost the evaluation measures.
        """
        self.roots, self.revoked_revisions, self.digests = set(), {}, set()
        self._classes = {}
        for idx in sorted(self._removals):
            st = self._removals[idx]
            if self._retired.get(idx) != st.artifact:
                self._apply(st)

    def ingest_snapshot(self, snap: GraphSnapshot, published: dict,
                        log: MerkleLog) -> bool:
        """A snapshot defines what a revocation reaches, so it is logged too.

        Accepting one on a signature alone would let an issuer serve different
        graphs to different clients undetectably -- the same split view the
        removal path is protected against, applied to the predicate instead of
        the statement.

        Acceptance is monotone in log order for the same reason a tree head is:
        a superseded snapshot stays signed and stays logged forever, so without
        this an old one can be replayed to narrow a closure that a repaired
        graph had already widened -- undoing a revocation's reach while looking
        entirely legitimate to a monitor.
        """
        body = b"snapshot:" + snap.digest()
        try:
            self.pub.verify(published["sig"], body)
        except Exception:
            return False
        index = published.get("index", -1)
        if not self._in_accepted_tree(body, index, log):
            return False
        if index <= self._snapshot_index:
            return False
        self.snapshot = snap
        self._snapshot_index = index
        self._ancestor_cache.clear()
        return True

    def refresh(self, sth: dict, proof: Optional[list] = None,
                now: Optional[float] = None) -> bool:
        """Accept a signed tree head, or refuse it and stay stale.

        Four things have to hold before the clock is reset: the signature is
        the issuer's, the tree has not shrunk, the previously accepted head is
        provably a prefix of this one, and the head's *signed* timestamp is
        newer than the one already held and not implausibly far ahead of local
        time. Refusing leaves `_sth_time` where it was, so a client fed a
        forked, rolled-back or replayed log ages into staleness rather than
        silently adopting it -- the failure a monitor is supposed to catch must
        not be one the client quietly absorbs.

        The clock is set from the signed timestamp rather than from local
        receipt time. Setting it locally is what makes replay free: an issuer
        or an interposing cache can serve one valid head indefinitely and the
        client reports itself fresh forever while never learning a statement
        published after it.
        """
        size, root = sth.get("size"), sth.get("root")
        ts_ms = sth.get("timestamp_ms")
        if not isinstance(size, int) or not isinstance(root, (bytes,
                                                              bytearray)):
            return False
        if not isinstance(ts_ms, int):
            return False
        try:
            self.pub.verify(sth["sig"],
                            b"sth:" + struct.pack(">Q", size) + bytes(root)
                            + struct.pack(">Q", ts_ms))
        except Exception:
            return False
        wall = now if now is not None else time.time()
        ts = ts_ms / 1000.0
        if ts > wall + self.clock_skew_s:
            return False                      # future-dated head
        if self._sth_size and ts <= self._sth_time:
            return False                      # replay or reorder
        if size < self._sth_size:
            return False                      # rollback
        if size == self._sth_size and bytes(root) != self._sth_root:
            return False                      # fork at equal size
        if self._sth_size and size > self._sth_size:
            if proof is None or not MerkleLog.verify_consistency(
                    self._sth_size, size, self._sth_root, bytes(root), proof):
                return False                  # unproven append
        self._sth_size, self._sth_root = size, bytes(root)
        self._sth_time = ts
        # Kept so a receipt can carry the issuer's own signature over this
        # head. Without it a receipt's log position rests on the asserter's
        # word, and the asserter is the party the receipt exists to check.
        self._sth_sig = bytes(sth["sig"])
        self._sth_ts_ms = ts_ms
        return True

    # -- the predicate --------------------------------------------------

    def _ancestors(self, artifact: str) -> set:
        """Transitive parents in the snapshot in force at verification time."""
        if self.snapshot is None:
            return set()
        if artifact in self._ancestor_cache:
            return self._ancestor_cache[artifact]
        seen, q = set(), deque([artifact])
        while q:
            cur = q.popleft()
            for p in self.snapshot.parents.get(cur, ()):  # type: ignore[union-attr]
                if p not in seen:
                    seen.add(p)
                    q.append(p)
        # Bounded: this runs inside a serving process that may check
        # unboundedly many artifacts, and an unbounded cache would make the
        # loader-path cost a memory leak instead of a lookup. Insertion order
        # gives FIFO eviction without a second structure.
        if len(self._ancestor_cache) >= self._cache_max:
            self._ancestor_cache.pop(next(iter(self._ancestor_cache)))
        self._ancestor_cache[artifact] = seen
        return seen

    _STRICTNESS = {"flag": 0, "warn": 1, "refuse": 2}

    def _descendant_action(self, revoked: set) -> tuple:
        """The strictest action the policy assigns any revoked ancestor.

        Every class of every statement in force on those ancestors counts, so
        one refusing class outweighs any number of flagging ones. A class the
        policy does not name, or an action it does not know, refuses.
        """
        best = None
        for root in sorted(revoked):
            for cls in sorted(self._classes.get(root) or {""}):
                act = self.descendant_policy.get(cls, "refuse")
                if act not in self._STRICTNESS:
                    act = "refuse"
                if (best is None
                        or self._STRICTNESS[act] > self._STRICTNESS[best[0]]):
                    best = (act, cls, root)
        return best

    def check(self, artifact: str, revision: str = "",
              content_digest: str = "", now: Optional[float] = None) -> dict:
        """Allow or refuse a load, with the reason and the log position.

        Staleness is graded rather than binary. Statements already held stay
        enforced however old the head is -- an expired CRL does not un-revoke
        the certificates on it -- and what staleness costs is knowledge of
        statements issued since. Between `stale_after_s` and
        `hard_fail_after_s` a fail-open client therefore still refuses known
        revoked lineage and marks everything else `degraded`, so the caller can
        see it is being served an answer the client cannot stand behind. Past
        the hard bound the client stops pretending and refuses.
        """
        now = now if now is not None else time.time()
        age = now - self._sth_time
        log_stale = age > self.stale_after_s

        if log_stale and (age > self.hard_fail_after_s or not self.fail_open):
            reason = ("stale log beyond bound" if age > self.hard_fail_after_s
                      else "stale log")
            return {"allow": False, "reason": reason, "root": None,
                    "degraded": True, "log_age_s": age,
                    "snapshot_id": None, "snapshot_age_s": None}

        snap_age = (None if self.snapshot is None
                    else now - self.snapshot.built_utc)
        snap_stale = (snap_age is not None
                      and snap_age > self.snapshot_stale_after_s)
        base = {"degraded": log_stale or snap_stale, "log_age_s": age,
                "snapshot_id": (None if self.snapshot is None
                                else self.snapshot.snapshot_id),
                "snapshot_age_s": snap_age}
        if content_digest and content_digest in self.digests:
            return {"allow": False, "reason": "revoked content digest",
                    "root": None, **base}
        if artifact in self.roots:
            return {"allow": False, "reason": "revoked artifact",
                    "root": artifact, **base}
        rev = self.revoked_revisions.get(artifact)
        if rev is not None:
            # A caller that does not say which revision it is about to load
            # cannot be cleared, because the statement covers some of them.
            if not revision:
                return {"allow": False, "reason": "revoked revision, "
                        "unspecified", "root": artifact, **base}
            if revision in rev:
                return {"allow": False, "reason": "revoked revision",
                        "root": artifact, **base}
        anc = self._ancestors(artifact)
        hit = anc & self.roots
        if hit and self.descendant_policy is None:
            return {"allow": False, "reason": "revoked ancestor",
                    "root": sorted(hit)[0], **base}
        # Revision-scoped revocation is precise at the artifact it names and
        # conservative below it: snapshot edges record a parent, not the parent
        # revision a child was derived from, so which descendants inherit the
        # revocation is not decidable from the graph and we refuse them all.
        part = anc & set(self.revoked_revisions)
        if part and self.descendant_policy is None:
            return {"allow": False, "reason": "ancestor revision revoked; "
                    "graph has no revision granularity",
                    "root": sorted(part)[0], **base}
        if hit or part:
            action, cls, root = self._descendant_action(hit | part)
            if action == "refuse":
                reason = ("revoked ancestor" if root in hit else
                          "ancestor revision revoked; graph has no revision "
                          "granularity")
                return {"allow": False, "reason": reason, "root": root,
                        **base}
            return {"allow": True, "root": root, **base, "action": action,
                    "reason": f"revoked ancestor, {cls} class, {action}"}
        if log_stale:
            why = "no revoked lineage in a stale log"
        elif snap_stale:
            why = "no revoked lineage in a stale snapshot"
        else:
            why = "no revoked lineage"
        return {"allow": True, "root": None, **base, "reason": why}

    # -- receipts -------------------------------------------------------

    def receipt(self, artifacts: Iterable[str],
                now: Optional[float] = None) -> dict:
        """A third-party-checkable statement about a deployment configuration.

        Checkable means signed, attributable and self-describing: a signature
        over a body that does not name its asserter is checkable only against a
        key the checker was separately handed, which is not a property anyone
        can rely on. The log position is taken
        from the head the client actually accepted, never from the caller: a
        receipt naming a position its issuer never verified against is a claim
        about a log state nobody holds. `clean` is asserted only by a client
        that is not degraded, since a client which has not refreshed cannot
        distinguish "nothing revoked" from "nothing learned".

        Deliberately NOT a privacy bound on a derivative model: per-instance
        privacy claims about an arbitrary fine-tune are not deliverable, and
        pretending otherwise would replace a checkable systems statement with an
        unverifiable one. Receipt soundness is exactly graph completeness, which
        is why the snapshot is carried by digest and not by name: the id is a
        free string the issuer chooses, so two different graphs may share one,
        and a receipt naming rather than fixing its snapshot lets two
        contradictory verdicts both verify. The digest is what the log commits
        to, so a receipt is re-evaluable against the exact graph that produced
        it once the graph improves.
        """
        arts = list(artifacts)
        results = [self.check(a, now=now) for a in arts]
        degraded = any(r["degraded"] for r in results)
        body = _canon({
            "artifacts": arts,
            "asserted_by": self.identity,
            "clean": all(r["allow"] for r in results) and not degraded,
            "degraded": degraded,
            "log_size": self._sth_size,
            "log_root": self._sth_root.hex(),
            "log_timestamp": self._sth_time,
            # The issuer's own signature over that head, so a checker can
            # confirm the log state against the issuer's key rather than
            # against the assertion of the party it is auditing.
            "log_sth_sig": self._sth_sig.hex(),
            "log_sth_timestamp_ms": self._sth_ts_ms,
            # The thresholds `degraded` was decided against. A freshness verdict
            # without its bound is uncheckable: "not degraded" under a one-year
            # staleness allowance is not the same claim as under a one-day one,
            # and a reader who cannot tell them apart cannot use either.
            "stale_after_s": self.stale_after_s,
            "snapshot_stale_after_s": self.snapshot_stale_after_s,
            "log_age_s": (now if now is not None else time.time())
            - self._sth_time,
            "snapshot_id": self.snapshot.snapshot_id if self.snapshot else None,
            "snapshot_digest": (self.snapshot.digest().hex()
                                if self.snapshot else None),
            "failures": [{"artifact": a, "reason": r["reason"],
                          "root": r["root"]}
                         for a, r in zip(arts, results) if not r["allow"]],
        })
        return {"body": body, "sig": self._receipt_sk.sign(body)}


def verify_receipt(published: dict, receipt_pub: bytes,
                   issuer_pub: Optional[bytes] = None) -> Optional[dict]:
    """Check a receipt's signature; return its body, or None if it does not.

    Passing `issuer_pub` also checks the tree head the receipt claims to have
    been evaluated against, against the issuer's key. That is the difference
    between a receipt that says which log state it saw and one that proves it:
    without the second check the position is the asserter's word, and the
    asserter is the party being audited.
    """
    try:
        Ed25519PublicKey.from_public_bytes(receipt_pub).verify(
            published["sig"], published["body"])
        b = json.loads(published["body"].decode())
        if issuer_pub is not None:
            Ed25519PublicKey.from_public_bytes(issuer_pub).verify(
                bytes.fromhex(b["log_sth_sig"]),
                b"sth:" + struct.pack(">Q", b["log_size"])
                + bytes.fromhex(b["log_root"])
                + struct.pack(">Q", b["log_sth_timestamp_ms"]))
    except Exception:
        return None
    return b
