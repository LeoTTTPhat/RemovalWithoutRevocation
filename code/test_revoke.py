"""Tests for Revoke, written against the properties Section 5 claims.

Three of these exist because the claims were once false in the code rather
than in the prose: consistency was checked by recomputing the whole tree,
`refresh` ignored the head it was handed, and fail-open was configurable but
had no behaviour attached. A claim in a paper that no test pins is a claim
about the authors' intentions.

Run: python3 -m unittest discover -s code -p 'test_*.py'
"""

from __future__ import annotations

import hashlib
import struct
import unittest

from cryptography.hazmat.primitives import serialization

from revoke import (
    GraphSnapshot, Issuer, MerkleLog, RemovalStatement, RevocationClient,
    leaf_hash, node_hash, verify_receipt,
)


def mth(hashes: list) -> bytes:
    """RFC 6962 MTH, defined independently of the implementation."""
    n = len(hashes)
    if n == 0:
        return hashlib.sha256(b"").digest()
    if n == 1:
        return hashes[0]
    k = 1
    while k * 2 < n:
        k *= 2
    return node_hash(mth(hashes[:k]), mth(hashes[k:]))


def statement(name: str, digest: str = "",
              revisions: tuple = ()) -> RemovalStatement:
    """Whole-artifact by default; naming revisions scopes the statement.

    The default used to name a revision, which every test then relied on being
    ignored -- so nothing exercised the distinction and the client silently
    dropped the field.
    """
    return RemovalStatement(artifact=name, revisions=revisions,
                            content_digest=digest, reason_class="policy",
                            issuer="hub", timestamp=0.0)


def advance(cli: RevocationClient, iss: Issuer, now: float = 0.0) -> bool:
    """Move a client to the issuer's current head, with the proof it demands.

    A statement is only ingestible once the head covering it has been accepted,
    so every test that publishes has to do this; that is the property, not
    boilerplate.
    """
    sth = iss.signed_tree_head(now=now)
    proof = (iss.log.consistency_proof(cli._sth_size, sth["size"])
             if cli._sth_size else None)
    return cli.refresh(sth, proof, now=now)


class TestMerkleShape(unittest.TestCase):

    def test_root_matches_rfc6962_mth(self):
        log = MerkleLog()
        for n in range(64):
            self.assertEqual(log.root(), mth(log.leaves), f"n={n}")
            log.append(f"leaf-{n}".encode())

    def test_leaf_and_node_domains_are_separated(self):
        self.assertNotEqual(leaf_hash(b"x"), node_hash(b"", b"x"))

    def test_second_preimage_across_tree_sizes(self):
        """A two-leaf tree's root must not be usable as a one-leaf tree's."""
        a, b = MerkleLog(), MerkleLog()
        a.append(b"x")
        a.append(b"y")
        b.append(node_hash(leaf_hash(b"x"), leaf_hash(b"y")))
        self.assertNotEqual(a.root(), b.root())


class TestInclusion(unittest.TestCase):

    def test_every_leaf_of_every_tree(self):
        log = MerkleLog()
        for n in range(1, 33):
            log.append(f"leaf-{n}".encode())
            root = log.root()
            for i in range(n):
                self.assertTrue(MerkleLog.verify_inclusion(
                    log.leaves[i], i, log.inclusion_proof(i), root, n),
                    f"n={n} i={i}")

    def test_forged_leaf_is_rejected(self):
        log = MerkleLog()
        for n in range(9):
            log.append(f"leaf-{n}".encode())
        self.assertFalse(MerkleLog.verify_inclusion(
            leaf_hash(b"never-logged"), 3, log.inclusion_proof(3), log.root(),
            len(log)))

    def test_proof_for_wrong_index_is_rejected(self):
        log = MerkleLog()
        for n in range(9):
            log.append(f"leaf-{n}".encode())
        self.assertFalse(MerkleLog.verify_inclusion(
            log.leaves[3], 3, log.inclusion_proof(5), log.root(), len(log)))

    def test_a_genuine_proof_does_not_verify_at_a_claimed_position(self):
        """Position is checked, not carried.

        Reading each step's direction off the proof leaves the index an
        unverified label: one honest proof then verifies at every position
        whose path happens to share the same shape. A caller fetching proofs
        out of band cannot tell where a logged entry actually sits, and the
        snapshot path spends that position on monotonicity.
        """
        log = MerkleLog()
        for n in range(1, 34):
            log.append(f"leaf-{n}".encode())
        for i in range(len(log)):
            proof = log.inclusion_proof(i)
            for j in range(len(log)):
                ok = MerkleLog.verify_inclusion(
                    log.leaves[i], j, proof, log.root(), len(log))
                self.assertEqual(ok, i == j, f"leaf {i} claimed at {j}")

    def test_index_outside_the_tree_is_rejected(self):
        log = MerkleLog()
        for n in range(9):
            log.append(f"leaf-{n}".encode())
        p = log.inclusion_proof(3)
        for bad in (-1, 9, 100):
            self.assertFalse(MerkleLog.verify_inclusion(
                log.leaves[3], bad, p, log.root(), len(log)))


class TestConsistency(unittest.TestCase):
    """The property that makes withdrawal detectable."""

    def test_all_size_pairs_up_to_33(self):
        log = MerkleLog()
        roots = [log.root()]
        for n in range(1, 34):
            log.append(f"leaf-{n}".encode())
            roots.append(log.root())
        for old in range(34):
            for new in range(old, 34):
                self.assertTrue(MerkleLog.verify_consistency(
                    old, new, roots[old], roots[new],
                    log.consistency_proof(old, new)), f"{old}->{new}")

    def test_proof_is_logarithmic_not_the_whole_log(self):
        """A verifier that needs every leaf is not verifying anything."""
        log = MerkleLog()
        for n in range(1024):
            log.append(f"leaf-{n}".encode())
        self.assertLessEqual(len(log.consistency_proof(512, 1024)), 20)

    def test_a_withdrawn_statement_has_no_consistency_proof(self):
        """Remove a logged leaf and re-log: the old head is unreachable."""
        log = MerkleLog()
        for n in range(8):
            log.append(f"leaf-{n}".encode())
        old_size, old_root = len(log), log.root()

        forked = MerkleLog()
        for n in range(8):
            if n == 5:
                continue                       # the statement being withdrawn
            forked.append(f"leaf-{n}".encode())
        for n in range(8, 12):
            forked.append(f"leaf-{n}".encode())

        # No proof the forger can offer is accepted: try every proof the
        # forked log can produce, plus the honest log's own proof.
        for candidate in (forked.consistency_proof(old_size, len(forked)),
                          log.consistency_proof(old_size, len(log)), []):
            self.assertFalse(MerkleLog.verify_consistency(
                old_size, len(forked), old_root, forked.root(), candidate))

    def test_truncation_is_rejected(self):
        log = MerkleLog()
        for n in range(16):
            log.append(f"leaf-{n}".encode())
        self.assertFalse(MerkleLog.verify_consistency(
            12, 8, log.root(12), log.root(8), []))

    def test_overlong_proof_is_rejected(self):
        log = MerkleLog()
        for n in range(16):
            log.append(f"leaf-{n}".encode())
        proof = log.consistency_proof(5, 16) + [b"\x00" * 32]
        self.assertFalse(MerkleLog.verify_consistency(
            5, 16, log.root(5), log.root(16), proof))


class TestSignedTreeHead(unittest.TestCase):
    """`refresh` once took an STH and dropped it on the floor."""

    def setUp(self):
        self.iss = Issuer("hub")
        self.cli = RevocationClient(self.iss.pub_bytes())

    def _sth(self, now=1000.0):
        return self.iss.signed_tree_head(now=now)

    def _forge(self, size, root, now):
        """An STH in the issuer's own hand, for heads it would never emit."""
        ts = int(now * 1000)
        return {"size": size, "root": root, "timestamp_ms": ts,
                "sig": self.iss._sk.sign(
                    b"sth:" + struct.pack(">Q", size) + root
                    + struct.pack(">Q", ts))}

    def test_valid_head_is_accepted_and_resets_the_clock(self):
        self.iss.publish_removal(statement("o/a"))
        self.assertTrue(self.cli.refresh(self._sth(), now=1000.0))
        self.assertEqual(self.cli._sth_size, 1)

    def test_unsigned_head_is_refused_and_client_stays_stale(self):
        self.iss.publish_removal(statement("o/a"))
        self.cli.refresh(self._sth(), now=1000.0)
        other = Issuer("impostor")
        bad = other.signed_tree_head(now=2000.0)
        self.assertFalse(self.cli.refresh(bad, now=2000.0))
        self.assertEqual(self.cli._sth_time, 1000.0)   # clock not advanced

    def test_tampered_size_is_refused(self):
        self.iss.publish_removal(statement("o/a"))
        sth = self._sth()
        sth["size"] = 99
        self.assertFalse(self.cli.refresh(sth, now=1000.0))

    def test_rollback_is_refused(self):
        for a in "abcd":
            self.iss.publish_removal(statement(f"o/{a}"))
        self.assertTrue(self.cli.refresh(self._sth(), now=1000.0))
        old = self._forge(2, self.iss.log.root(2), 2000.0)
        self.assertFalse(self.cli.refresh(old, now=2000.0))

    def test_fork_at_equal_size_is_refused(self):
        self.iss.publish_removal(statement("o/a"))
        self.assertTrue(self.cli.refresh(self._sth(), now=1000.0))
        forged = self._forge(1, b"\xff" * 32, 2000.0)
        self.assertFalse(self.cli.refresh(forged, now=2000.0))

    def test_append_without_a_consistency_proof_is_refused(self):
        self.iss.publish_removal(statement("o/a"))
        self.assertTrue(self.cli.refresh(self._sth(), now=1000.0))
        old_size = self.cli._sth_size
        for a in "bcd":
            self.iss.publish_removal(statement(f"o/{a}"))
        self.assertFalse(self.cli.refresh(self._sth(now=2000.0), now=2000.0))
        self.assertTrue(self.cli.refresh(
            self._sth(now=2000.0),
            proof=self.iss.log.consistency_proof(old_size), now=2000.0))

    def test_replayed_head_does_not_reset_the_clock(self):
        """The attack the timestamp is in the signature for.

        An issuer that stops publishing, or a cache that withholds, can serve a
        head that was valid when it was signed. If freshness came from local
        receipt time the client would call itself current forever and the
        staleness escalation would never fire against the one adversary it is
        for.
        """
        self.iss.publish_removal(statement("o/a"))
        sth = self._sth(now=1000.0)
        self.assertTrue(self.cli.refresh(sth, now=1000.0))
        # the identical head, served a fortnight later
        later = 1000.0 + 2 * 604800.0
        self.assertFalse(self.cli.refresh(sth, now=later))
        self.assertEqual(self.cli._sth_time, 1000.0)
        v = self.cli.check("o/unrelated", now=later)
        self.assertTrue(v["degraded"])
        self.assertGreater(v["log_age_s"], self.cli.hard_fail_after_s)

    def test_future_dated_head_is_refused(self):
        """Otherwise the issuer buys itself arbitrary silence in one signature."""
        self.iss.publish_removal(statement("o/a"))
        ahead = self._sth(now=1000.0 + 86400.0)
        self.assertFalse(self.cli.refresh(ahead, now=1000.0))
        self.assertEqual(self.cli._sth_size, 0)


class TestStaleness(unittest.TestCase):
    """fail_open was a constructor argument with no behaviour behind it."""

    def setUp(self):
        self.iss = Issuer("hub")
        self.pub = self.iss.publish_removal(statement("o/bad"))

    def _client(self, fail_open):
        c = RevocationClient(self.iss.pub_bytes(), stale_after_s=10.0,
                             hard_fail_after_s=100.0, fail_open=fail_open)
        c.refresh(self.iss.signed_tree_head(now=0.0), now=0.0)
        self.assertTrue(c.ingest_removal(self.pub, self.iss.log))
        snap = GraphSnapshot("s1", {"o/child": ["o/bad"]}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(c, self.iss, now=1.0)
        self.assertTrue(c.ingest_snapshot(snap, psnap, self.iss.log))
        return c

    def test_fresh_client_enforces_and_is_not_degraded(self):
        c = self._client(True)
        self.assertFalse(c.check("o/bad", now=5.0)["allow"])
        self.assertTrue(c.check("o/clean", now=5.0)["allow"])
        self.assertFalse(c.check("o/clean", now=5.0)["degraded"])

    def test_fail_open_allows_unknown_but_marks_it_degraded(self):
        c = self._client(True)
        r = c.check("o/clean", now=50.0)
        self.assertTrue(r["allow"])
        self.assertTrue(r["degraded"])

    def test_fail_open_still_refuses_what_it_already_knows(self):
        """A stale CRL does not un-revoke the certificates listed on it."""
        c = self._client(True)
        self.assertFalse(c.check("o/bad", now=50.0)["allow"])
        self.assertFalse(c.check("o/child", now=50.0)["allow"])
        self.assertEqual(c.check("o/child", now=50.0)["reason"],
                         "revoked ancestor")

    def test_fail_closed_refuses_everything_once_stale(self):
        c = self._client(False)
        r = c.check("o/clean", now=50.0)
        self.assertFalse(r["allow"])
        self.assertEqual(r["reason"], "stale log")

    def test_fail_open_escalates_past_the_hard_bound(self):
        c = self._client(True)
        r = c.check("o/clean", now=500.0)
        self.assertFalse(r["allow"])
        self.assertEqual(r["reason"], "stale log beyond bound")


class TestEnforcementPredicate(unittest.TestCase):

    def setUp(self):
        self.iss = Issuer("hub")
        self.cli = RevocationClient(self.iss.pub_bytes())
        self.cli.refresh(self.iss.signed_tree_head(), now=0.0)

    def _accept(self, *snapshots):
        """Publish nothing further, advance the head, ingest the snapshots."""
        advance(self.cli, self.iss)
        for snap, pub in snapshots:
            self.assertTrue(self.cli.ingest_snapshot(snap, pub, self.iss.log))

    def test_revocation_is_root_anchored_and_transitive(self):
        pub = self.iss.publish_removal(statement("o/root"))
        snap = GraphSnapshot("s", {"o/c1": ["o/root"], "o/c2": ["o/c1"],
                                   "o/c3": ["o/c2"], "o/other": []}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.assertTrue(self.cli.ingest_removal(pub, self.iss.log))
        self.assertTrue(self.cli.ingest_snapshot(snap, psnap, self.iss.log))
        for a in ("o/root", "o/c1", "o/c2", "o/c3"):
            self.assertFalse(self.cli.check(a, now=1.0)["allow"], a)
        self.assertTrue(self.cli.check("o/other", now=1.0)["allow"])

    def test_republication_is_caught_by_edge_or_digest_and_not_otherwise(self):
        """The three republishing modes, including the one that gets through.

        A silent requantization defeats both client-side keys: new bytes, so no
        digest equality, and no declaration, so no edge. Asserting that it is
        *allowed* keeps the paper's claimed gap a tested property rather than a
        caveat that could silently stop being true.
        """
        pub = self.iss.publish_removal(statement("o/root", digest="d:root"))
        snap = GraphSnapshot("s", {"mirror/declared-finetune": ["o/root"]}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.assertTrue(self.cli.ingest_removal(pub, self.iss.log))
        self.assertTrue(self.cli.ingest_snapshot(snap, psnap, self.iss.log))

        d = self.cli.check("mirror/declared-finetune", now=1.0)
        self.assertFalse(d["allow"])
        self.assertNotIn("digest", d["reason"])

        d = self.cli.check("mirror/verbatim", content_digest="d:root", now=1.0)
        self.assertFalse(d["allow"])
        self.assertIn("digest", d["reason"])

        self.assertTrue(self.cli.check("mirror/requantized",
                                       content_digest="d:requant",
                                       now=1.0)["allow"])

    def test_improving_the_graph_widens_revocations_already_issued(self):
        """The reason the closure is evaluated late rather than at issue."""
        pub = self.iss.publish_removal(statement("o/root"))
        thin = GraphSnapshot("s1", {"o/c1": ["o/root"]}, 0.0)
        pthin = self.iss.publish_snapshot(thin)
        advance(self.cli, self.iss)
        self.cli.ingest_removal(pub, self.iss.log)
        self.cli.ingest_snapshot(thin, pthin, self.iss.log)
        self.assertTrue(self.cli.check("o/hidden", now=1.0)["allow"])

        fat = GraphSnapshot("s2", {"o/c1": ["o/root"],
                                   "o/hidden": ["o/root"]}, 1.0)
        pfat = self.iss.publish_snapshot(fat)
        advance(self.cli, self.iss, now=1.0)
        self.cli.ingest_snapshot(fat, pfat, self.iss.log)
        self.assertFalse(self.cli.check("o/hidden", now=1.0)["allow"])

    def test_content_digest_catches_a_reupload_with_no_edge(self):
        pub = self.iss.publish_removal(statement("o/root", digest="sha256:ab"))
        snap = GraphSnapshot("s", {}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.cli.ingest_removal(pub, self.iss.log)
        self.cli.ingest_snapshot(snap, psnap, self.iss.log)
        r = self.cli.check("stranger/unrelated", content_digest="sha256:ab",
                           now=1.0)
        self.assertFalse(r["allow"])
        self.assertEqual(r["reason"], "revoked content digest")

    def test_revision_scoped_statement_refuses_only_the_named_revision(self):
        pub = self.iss.publish_removal(
            statement("o/root", revisions=("v2",)))
        snap = GraphSnapshot("s", {}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.cli.ingest_removal(pub, self.iss.log)
        self.cli.ingest_snapshot(snap, psnap, self.iss.log)
        self.assertNotIn("o/root", self.cli.roots)
        bad = self.cli.check("o/root", revision="v2", now=1.0)
        self.assertFalse(bad["allow"])
        self.assertEqual(bad["reason"], "revoked revision")
        self.assertTrue(self.cli.check("o/root", revision="v1",
                                       now=1.0)["allow"])

    def test_whole_artifact_revocation_wins_in_either_arrival_order(self):
        """`roots` or `revoked_revisions`, never both, however they arrive.

        The wider statement has to win in both orders. If arrival order decided
        it, an issuer could narrow a revocation already in force by publishing a
        revision-scoped statement afterwards.
        """
        for order in ("wide-first", "narrow-first"):
            iss = Issuer("hub")
            cli = RevocationClient(iss.pub_bytes())
            wide = statement("o/root")
            narrow = statement("o/root", revisions=("v2",))
            first, second = ((wide, narrow) if order == "wide-first"
                             else (narrow, wide))
            p1 = iss.publish_removal(first)
            p2 = iss.publish_removal(second)
            snap = GraphSnapshot("s", {}, 0.0)
            psnap = iss.publish_snapshot(snap)
            advance(cli, iss)
            self.assertTrue(cli.ingest_removal(p1, iss.log), order)
            self.assertTrue(cli.ingest_removal(p2, iss.log), order)
            cli.ingest_snapshot(snap, psnap, iss.log)
            self.assertIn("o/root", cli.roots, order)
            self.assertNotIn("o/root", cli.revoked_revisions, order)
            # every revision refused, not just the one named
            self.assertFalse(cli.check("o/root", revision="v1",
                                       now=1.0)["allow"], order)

    def test_unspecified_revision_cannot_be_cleared(self):
        """Not saying which revision is not the same as saying a clean one."""
        pub = self.iss.publish_removal(
            statement("o/root", revisions=("v2",)))
        snap = GraphSnapshot("s", {}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.cli.ingest_removal(pub, self.iss.log)
        self.cli.ingest_snapshot(snap, psnap, self.iss.log)
        r = self.cli.check("o/root", now=1.0)
        self.assertFalse(r["allow"])
        self.assertEqual(r["reason"], "revoked revision, unspecified")

    def test_descendants_of_a_revision_revocation_are_refused_conservatively(self):
        """The graph records a parent, not the parent revision derived from.

        So a child of a partially-revoked artifact cannot be cleared, and the
        reason says why rather than claiming a precision the snapshot lacks.
        """
        pub = self.iss.publish_removal(
            statement("o/root", revisions=("v2",)))
        snap = GraphSnapshot("s", {"o/child": ["o/root"]}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.cli.ingest_removal(pub, self.iss.log)
        self.cli.ingest_snapshot(snap, psnap, self.iss.log)
        r = self.cli.check("o/child", revision="v1", now=1.0)
        self.assertFalse(r["allow"])
        self.assertIn("no revision granularity", r["reason"])
        self.assertEqual(r["root"], "o/root")

    def test_statement_from_another_issuer_is_not_ingested(self):
        other = Issuer("impostor")
        pub = other.publish_removal(statement("o/root"))
        self.assertFalse(self.cli.ingest_removal(pub, other.log))
        self.assertNotIn("o/root", self.cli.roots)

    def test_statement_not_in_the_log_is_not_ingested(self):
        """Validly signed, never appended, and aimed at an occupied index.

        The earlier version of this test corrupted the `root` field, which the
        client no longer reads, so it passed for the wrong reason.
        """
        self.iss.publish_removal(statement("o/logged"))
        advance(self.cli, self.iss)
        st = statement("o/never-logged")
        body = st.encode()
        forged = {"statement": st, "body": body, "sig": self.iss._sk.sign(body),
                  "index": 0, "root": self.iss.log.root(),
                  "size": len(self.iss.log)}
        self.assertFalse(self.cli.ingest_removal(forged, self.iss.log))
        self.assertNotIn("o/never-logged", self.cli.roots)

    def test_receipt_names_the_snapshot_it_was_evaluated_against(self):
        pub = self.iss.publish_removal(statement("o/root"))
        snap = GraphSnapshot("s1", {"o/c1": ["o/root"]}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.cli.ingest_removal(pub, self.iss.log)
        self.cli.ingest_snapshot(snap, psnap, self.iss.log)
        body = verify_receipt(self.cli.receipt(["o/c1", "o/fine"], now=1.0),
                              self.cli.receipt_pub.public_bytes(
                                  serialization.Encoding.Raw,
                                  serialization.PublicFormat.Raw))
        self.assertIsNotNone(body)
        self.assertFalse(body["clean"])
        self.assertEqual(body["snapshot_id"], "s1")
        self.assertEqual(body["snapshot_digest"], snap.digest().hex())
        self.assertEqual([f["artifact"] for f in body["failures"]], ["o/c1"])

    def test_receipt_names_who_asserted_it(self):
        """A signature over a body that does not say who signed it is checkable
        only against a key the checker was separately handed."""
        cli = RevocationClient(self.iss.pub_bytes(), identity="deployment-A")
        advance(cli, self.iss)
        pub_raw = cli.receipt_pub.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        body = verify_receipt(cli.receipt(["o/fine"], now=1.0), pub_raw)
        self.assertEqual(body["asserted_by"], "deployment-A")
        self.assertIsNone(verify_receipt(cli.receipt(["o/fine"], now=1.0),
                                         self.cli.receipt_pub.public_bytes(
                                             serialization.Encoding.Raw,
                                             serialization.PublicFormat.Raw)))

    def test_ancestor_cache_is_bounded(self):
        """The client sits inside a serving process that may check unboundedly
        many artifacts, so an unbounded cache turns a per-load lookup into a
        leak. Eviction must not change any verdict."""
        snap = GraphSnapshot("s1", {f"o/c{i}": ["o/root"] for i in range(50)},
                             0.0)
        psnap = self.iss.publish_snapshot(snap)
        pub = self.iss.publish_removal(statement("o/root"))
        advance(self.cli, self.iss)
        self.assertTrue(self.cli.ingest_snapshot(snap, psnap, self.iss.log))
        self.assertTrue(self.cli.ingest_removal(pub, self.iss.log))
        self.cli._cache_max = 8
        for i in range(50):
            self.assertFalse(self.cli.check(f"o/c{i}", now=1.0)["allow"])
        self.assertLessEqual(len(self.cli._ancestor_cache), 8)
        self.assertFalse(self.cli.check("o/c0", now=1.0)["allow"])

    def test_receipt_binds_the_snapshot_digest_not_its_name(self):
        """The id is a free string the issuer picks, so two different graphs
        may share one. Carrying only the name let two contradictory receipts
        --- same artifact, same head, same id, opposite verdicts --- both
        verify, which is the receipt-soundness claim failing in the code
        rather than in the prose.
        """
        pub = self.iss.publish_removal(statement("o/root"))
        advance(self.cli, self.iss)
        self.cli.ingest_removal(pub, self.iss.log)
        pub_raw = self.cli.receipt_pub.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)

        bodies = []
        for t, parents in enumerate(({"o/c1": ["o/root"]},
                                     {"o/c1": ["o/elsewhere"]}), start=1):
            snap = GraphSnapshot("s", parents, 0.0)
            psnap = self.iss.publish_snapshot(snap)
            advance(self.cli, self.iss, now=float(t))
            self.assertTrue(self.cli.ingest_snapshot(snap, psnap, self.iss.log))
            bodies.append(verify_receipt(self.cli.receipt(["o/c1"],
                                                          now=float(t)),
                                         pub_raw))

        self.assertFalse(bodies[0]["clean"])
        self.assertTrue(bodies[1]["clean"])
        self.assertEqual(bodies[0]["snapshot_id"], bodies[1]["snapshot_id"])
        self.assertNotEqual(bodies[0]["snapshot_digest"],
                            bodies[1]["snapshot_digest"])

    def test_receipt_is_signed_and_tamper_evident(self):
        """A receipt no third party can check is not a receipt."""
        pub = self.iss.publish_removal(statement("o/root"))
        snap = GraphSnapshot("s1", {"o/c1": ["o/root"]}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.assertTrue(self.cli.ingest_removal(pub, self.iss.log))
        self.assertTrue(self.cli.ingest_snapshot(snap, psnap, self.iss.log))
        pub_raw = self.cli.receipt_pub.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        rec = self.cli.receipt(["o/c1"], now=1.0)
        self.assertIsNotNone(verify_receipt(rec, pub_raw))
        self.assertIn(b'"clean":false', rec["body"])
        forged = dict(rec, body=rec["body"].replace(b'"clean":false',
                                                    b'"clean":true '))
        self.assertIsNone(verify_receipt(forged, pub_raw))
        # The digest specifically: a receipt that merely carries it alongside
        # the signature would survive this, and would then attest a verdict
        # under a graph it does not pin down.
        real = snap.digest().hex().encode()
        self.assertIn(real, rec["body"])
        swapped = dict(rec, body=rec["body"].replace(real, b"00" * 32))
        self.assertIsNone(verify_receipt(swapped, pub_raw))

    def test_receipt_log_position_is_the_head_the_client_accepted(self):
        """Not the caller's word for it: a position never verified is a claim
        about a log state nobody holds."""
        self.iss.publish_removal(statement("o/root"))
        advance(self.cli, self.iss)
        pub_raw = self.cli.receipt_pub.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        body = verify_receipt(self.cli.receipt(["o/fine"], now=1.0), pub_raw)
        self.assertEqual(body["log_size"], self.cli._sth_size)
        self.assertEqual(body["log_root"], self.cli._sth_root.hex())

    def test_receipt_carries_the_issuers_own_signature_over_that_head(self):
        """Otherwise the log state is the asserter's word for it.

        A receipt exists to be checked by someone who does not trust the
        client that issued it. Naming a size and a root proves nothing to that
        reader unless the issuer's signature over the pair travels with them,
        so a client is free to attest against a head no issuer ever signed.
        """
        self.iss.publish_removal(statement("o/root"))
        advance(self.cli, self.iss, now=5.0)
        pub_raw = self.cli.receipt_pub.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        rec = self.cli.receipt(["o/fine"], now=6.0)
        self.assertIsNotNone(verify_receipt(rec, pub_raw,
                                            self.iss.pub_bytes()))
        # Same body under a head the issuer never signed: the receipt
        # signature still checks, the issuer check is what refuses it.
        other = Issuer("impostor")
        self.assertIsNotNone(verify_receipt(rec, pub_raw))
        self.assertIsNone(verify_receipt(rec, pub_raw, other.pub_bytes()))

    def test_receipt_states_the_thresholds_its_verdict_was_decided_under(self):
        """`degraded: false` is uninterpretable without the bound behind it."""
        advance(self.cli, self.iss)
        pub_raw = self.cli.receipt_pub.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        b = verify_receipt(self.cli.receipt(["o/fine"], now=1.0), pub_raw)
        self.assertEqual(b["stale_after_s"], self.cli.stale_after_s)
        self.assertEqual(b["snapshot_stale_after_s"],
                         self.cli.snapshot_stale_after_s)
        self.assertLess(b["log_age_s"], b["stale_after_s"])
        self.assertFalse(b["degraded"])
        # A checker holding a stricter bound than the asserter can now say so.
        far = verify_receipt(self.cli.receipt(["o/fine"], now=3600.0), pub_raw)
        self.assertFalse(far["degraded"])
        self.assertGreater(far["log_age_s"], 600.0)

    def test_degraded_client_does_not_certify_clean(self):
        """A client that has not refreshed cannot tell "nothing revoked" from
        "nothing learned"."""
        advance(self.cli, self.iss)
        pub_raw = self.cli.receipt_pub.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        fresh = verify_receipt(self.cli.receipt(["o/fine"], now=1.0), pub_raw)
        self.assertTrue(fresh["clean"])
        stale = verify_receipt(
            self.cli.receipt(["o/fine"], now=self.cli.stale_after_s + 10.0),
            pub_raw)
        self.assertTrue(stale["degraded"])
        self.assertFalse(stale["clean"])

    def test_stale_snapshot_degrades_even_under_a_fresh_head(self):
        """The predicate reads the snapshot, not the log. A year-old graph
        behind a minute-old head is a stale answer."""
        snap = GraphSnapshot("s1", {"o/c1": ["o/root"]}, 0.0)
        psnap = self.iss.publish_snapshot(snap)
        advance(self.cli, self.iss)
        self.cli.ingest_snapshot(snap, psnap, self.iss.log)
        old = self.cli.snapshot_stale_after_s + 86400.0
        self.cli.refresh(self.iss.signed_tree_head(now=old), now=old)
        r = self.cli.check("o/fine", now=old)
        self.assertTrue(r["allow"])
        self.assertTrue(r["degraded"])
        self.assertEqual(r["snapshot_id"], "s1")
        self.assertGreater(r["snapshot_age_s"], self.cli.snapshot_stale_after_s)
        self.assertIn("stale snapshot", r["reason"])


class TestSplitView(unittest.TestCase):
    """The log is only accountability if enforcement is bound to the head.

    The first implementation verified inclusion against a root shipped with the
    statement, which proves the publisher is self-consistent -- exactly what a
    split-view issuer running a shadow log is. Driven against that version, a
    client accepted a statement from a shadow log and went on to *enforce* it,
    and accepted a snapshot that was signed but never appended.
    """

    def setUp(self):
        self.iss = Issuer("hub")
        self.cli = RevocationClient(self.iss.pub_bytes())
        # Asserted, not assumed: this silently returned False for a while, and
        # every case below then ran against a client holding no head at all,
        # passing on the empty-log short-circuit rather than on split view.
        self.assertTrue(self.cli.refresh(self.iss.signed_tree_head(now=0.0),
                                         now=0.0))

    def test_statement_from_a_shadow_log_is_refused(self):
        """The client holds a real head, so this is not the empty-log case.

        Same key, same index, a log the client never gossiped: the shadow entry
        is well-formed against its own tree and refused against the accepted one.
        """
        self.iss.publish_removal(statement("o/public"))
        advance(self.cli, self.iss)

        shadow = Issuer("hub")
        shadow._sk, shadow.pub = self.iss._sk, self.iss.pub
        pub = shadow.publish_removal(statement("victim/model"))
        self.assertEqual(pub["index"], 0)
        self.assertLess(pub["index"], self.cli._sth_size)
        self.assertFalse(self.cli.ingest_removal(pub, shadow.log))
        self.assertNotIn("victim/model", self.cli.roots)
        self.assertTrue(self.cli.check("victim/model", now=1.0)["allow"])

    def test_attacker_chosen_consistent_root_is_refused(self):
        """The old negative test used a garbage root, which is the easy case.

        Root and index are both real and both inside the accepted head, so
        nothing here is refused for being malformed or out of range. What the
        client checks is the binding between body and position against the head
        it gossiped; the root travelling with the statement is never consulted.
        """
        self.iss.publish_removal(statement("o/first"))
        pub = self.iss.publish_removal(statement("o/second"))
        advance(self.cli, self.iss)
        forged = dict(pub, index=0, root=self.iss.log.root())
        self.assertFalse(self.cli.ingest_removal(forged, self.iss.log))
        self.assertNotIn("o/second", self.cli.roots)
        self.assertTrue(self.cli.ingest_removal(pub, self.iss.log))

    def test_supplied_proof_is_verified_not_recomputed(self):
        """A proof handed to the client must be checked, not quietly replaced.

        The client normally asks the log for the proof, which leaves open the
        reading that it recomputes what it claims to verify. Passing a proof for
        the wrong leaf separates the two: a client that verifies refuses it, a
        client that recomputes accepts it and never notices.
        """
        self.iss.publish_removal(statement("o/first"))
        pub = self.iss.publish_removal(statement("o/second"))
        advance(self.cli, self.iss)
        wrong = self.iss.log.inclusion_proof(0, self.cli._sth_size)
        self.assertFalse(self.cli.ingest_removal(pub, self.iss.log, wrong))
        self.assertNotIn("o/second", self.cli.roots)
        right = self.iss.log.inclusion_proof(pub["index"], self.cli._sth_size)
        self.assertTrue(self.cli.ingest_removal(pub, self.iss.log, right))

    def test_statement_beyond_the_accepted_head_is_refused(self):
        """Issued after the head the client holds: outside what it can audit."""
        advance(self.cli, self.iss)
        pub = self.iss.publish_removal(statement("o/later"))
        self.assertFalse(self.cli.ingest_removal(pub, self.iss.log))
        advance(self.cli, self.iss)
        self.assertTrue(self.cli.ingest_removal(pub, self.iss.log))

    def test_unlogged_snapshot_is_refused(self):
        """A snapshot defines what a revocation reaches, so it is logged too.

        The head is advanced first so index 0 holds a real leaf: the refusal
        has to come from the snapshot not being at that position, not from the
        client having nothing to check against.
        """
        self.iss.publish_removal(statement("o/root"))
        advance(self.cli, self.iss)
        self.assertEqual(self.cli._sth_size, 1)
        snap = GraphSnapshot("s", {"o/c1": ["o/root"]}, 0.0)
        body = b"snapshot:" + snap.digest()
        forged = {"sig": self.iss._sk.sign(body), "index": 0}
        self.assertFalse(self.cli.ingest_snapshot(snap, forged, self.iss.log))
        self.assertIsNone(self.cli.snapshot)

    def test_two_snapshots_cannot_be_served_to_two_clients_undetectably(self):
        """Both are logged, so a monitor sees both; neither is deniable."""
        wide = GraphSnapshot("s", {"o/c1": ["o/root"]}, 0.0)
        narrow = GraphSnapshot("s", {}, 0.0)
        pw = self.iss.publish_snapshot(wide)
        advance(self.cli, self.iss)
        self.assertTrue(self.cli.ingest_snapshot(wide, pw, self.iss.log))
        # Serving `narrow` to a second client requires logging it as well.
        forged = dict(pw)
        self.assertFalse(self.cli.ingest_snapshot(narrow, forged,
                                                  self.iss.log))

    def test_a_statement_object_beside_the_signature_carries_no_authority(self):
        """Genuine body, genuine signature, genuine index; hostile sibling.

        Neither the signature nor the inclusion proof covers a parsed copy
        delivered alongside the bytes, so a client that read one would enforce
        a revocation absent from the log while suppressing the one in it --
        the equivocation the log exists to prevent, at no forgery cost. The
        client parses the signed bytes, so the sibling is inert rather than
        merely mismatched: tampering with it must not suppress an ingest
        either.
        """
        pub = self.iss.publish_removal(statement("hub/harmless"))
        advance(self.cli, self.iss)
        hostile = dict(pub, statement=statement("victim/model",
                                                digest="sha256:whatever"))
        self.assertEqual(hostile["body"], pub["body"])
        self.assertEqual(hostile["sig"], pub["sig"])

        self.assertTrue(self.cli.ingest_removal(hostile, self.iss.log))
        self.assertEqual(self.cli.roots, {"hub/harmless"})
        self.assertNotIn("sha256:whatever", self.cli.digests)
        self.assertTrue(self.cli.check("victim/model", now=1.0)["allow"])
        self.assertFalse(self.cli.check("hub/harmless", now=1.0)["allow"])

    def test_a_superseded_snapshot_cannot_be_replayed_to_narrow_a_closure(self):
        """A logged snapshot stays signed and included forever.

        Signature and inclusion therefore cannot separate the current graph
        from a stale one, and replaying the narrower predecessor un-refuses
        descendants the repaired graph had reached -- a revocation quietly
        losing reach, with every artifact the client checks still valid and a
        monitor seeing only a healthy sequence of snapshots.
        """
        narrow = GraphSnapshot("s1", {}, 1.0)
        pn = self.iss.publish_snapshot(narrow)
        repaired = GraphSnapshot("s2", {"o/hidden": ["o/root"]}, 2.0)
        pr = self.iss.publish_snapshot(repaired)
        pub = self.iss.publish_removal(statement("o/root"))
        advance(self.cli, self.iss)
        self.assertTrue(self.cli.ingest_snapshot(repaired, pr, self.iss.log))
        self.assertTrue(self.cli.ingest_removal(pub, self.iss.log))
        self.assertFalse(self.cli.check("o/hidden", now=1.0)["allow"])

        self.assertFalse(self.cli.ingest_snapshot(narrow, pn, self.iss.log))
        self.assertEqual(self.cli.snapshot.snapshot_id, "s2")
        self.assertFalse(self.cli.check("o/hidden", now=1.0)["allow"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
