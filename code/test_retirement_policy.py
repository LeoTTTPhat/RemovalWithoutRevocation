"""Tests for reinstatement and the per-class descendant policy.

Both were review findings against the submitted draft: reinstatement was
observed by the panel but not implemented, and every descendant inherited
every revocation whatever its reason. These pin the two additions. A
retirement withdraws exactly the removal it cites, and a per-class policy
changes what happens to descendants and nothing else.

Run: python3 -m pytest -q code/test_retirement_policy.py
"""

from __future__ import annotations

import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
)

from revoke import (
    GraphSnapshot, Issuer, RemovalStatement, RetirementStatement,
    RevocationClient,
)


def removal(name: str, digest: str = "", revisions: tuple = (),
            cls: str = "policy") -> RemovalStatement:
    return RemovalStatement(artifact=name, revisions=revisions,
                            content_digest=digest, reason_class=cls,
                            issuer="hub", timestamp=0.0)


def retirement(name: str, index: int) -> RetirementStatement:
    return RetirementStatement(kind="retirement", retires_index=index,
                               artifact=name, issuer="hub", timestamp=0.0)


class Feed:
    """An issuer, a client that has accepted a snapshot, and a forward clock.

    The client only ingests what a tree head it accepted covers, so every
    publish is followed by a sync; the clock moves forward because a head with
    an old timestamp is refused as a replay.
    """

    def __init__(self, parents: dict | None = None, **client_kw) -> None:
        self.iss = Issuer("hub")
        self.cli = RevocationClient(self.iss.pub_bytes(), **client_kw)
        self.now = 0.0
        snap = GraphSnapshot("s", dict(parents or {}), 0.0)
        psnap = self.iss.publish_snapshot(snap)
        self.sync()
        assert self.cli.ingest_snapshot(snap, psnap, self.iss.log)

    def sync(self) -> None:
        self.now += 1.0
        sth = self.iss.signed_tree_head(now=self.now)
        proof = (self.iss.log.consistency_proof(self.cli._sth_size,
                                                sth["size"])
                 if self.cli._sth_size else None)
        assert self.cli.refresh(sth, proof, now=self.now)

    def remove(self, st: RemovalStatement) -> dict:
        pub = self.iss.publish_removal(st)
        self.sync()
        assert self.cli.ingest_removal(pub, self.iss.log)
        return pub

    def retire(self, name: str, index: int) -> bool:
        pub = self.iss.publish_retirement(retirement(name, index))
        self.sync()
        return self.cli.ingest_retirement(pub, self.iss.log)

    def forge(self, st: RetirementStatement, key=None) -> dict:
        """Log a retirement the issuer's own checks would have stopped."""
        body = st.encode()
        sig = (key or self.iss._sk).sign(body)
        idx = self.iss.log.append(body)
        self.sync()
        return {"body": body, "sig": sig, "index": idx}

    def check(self, artifact: str, **kw) -> dict:
        return self.cli.check(artifact, now=self.now + 0.5, **kw)


class TestRetirement(unittest.TestCase):

    def test_retirement_lifts_the_artifact_its_bytes_and_descendants(self):
        f = Feed({"o/child": ["o/root"]})
        pub = f.remove(removal("o/root", digest="sha256:x"))
        self.assertFalse(f.check("o/root")["allow"])
        self.assertFalse(f.check("o/child")["allow"])
        self.assertFalse(f.check("m/mirror", content_digest="sha256:x")["allow"])
        self.assertTrue(f.retire("o/root", pub["index"]))
        self.assertTrue(f.check("o/root")["allow"])
        self.assertTrue(f.check("o/child")["allow"])
        self.assertTrue(f.check("m/mirror", content_digest="sha256:x")["allow"])

    def test_retirement_withdraws_only_the_entry_it_cites(self):
        """Two removals of one artifact need two retirements."""
        f = Feed()
        first = f.remove(removal("o/root"))
        f.remove(removal("o/root", cls="rights"))
        self.assertTrue(f.retire("o/root", first["index"]))
        self.assertFalse(f.check("o/root")["allow"])

    def test_later_removal_is_not_undone(self):
        f = Feed()
        first = f.remove(removal("o/root"))
        self.assertTrue(f.retire("o/root", first["index"]))
        self.assertTrue(f.check("o/root")["allow"])
        f.remove(removal("o/root"))
        self.assertFalse(f.check("o/root")["allow"])

    def test_retirement_must_follow_its_removal_in_the_log(self):
        f = Feed()
        f.remove(removal("o/root"))
        own_index = len(f.iss.log)
        pub = f.forge(retirement("o/root", own_index))
        self.assertEqual(pub["index"], own_index)
        self.assertFalse(f.cli.ingest_retirement(pub, f.iss.log))
        self.assertFalse(f.check("o/root")["allow"])

    def test_retirement_cannot_cite_another_artifacts_removal(self):
        f = Feed()
        pub = f.remove(removal("o/a"))
        with self.assertRaises(ValueError):
            f.iss.publish_retirement(retirement("o/b", pub["index"]))
        forged = f.forge(retirement("o/b", pub["index"]))
        self.assertFalse(f.cli.ingest_retirement(forged, f.iss.log))
        self.assertFalse(f.check("o/a")["allow"])

    def test_retirement_signed_by_another_key_is_refused(self):
        f = Feed()
        pub = f.remove(removal("o/root"))
        forged = f.forge(retirement("o/root", pub["index"]),
                         key=Ed25519PrivateKey.generate())
        self.assertFalse(f.cli.ingest_retirement(forged, f.iss.log))
        self.assertFalse(f.check("o/root")["allow"])

    def test_removal_and_retirement_bodies_are_not_interchangeable(self):
        f = Feed()
        rem = f.remove(removal("o/root"))
        ret = f.iss.publish_retirement(retirement("o/root", rem["index"]))
        f.sync()
        self.assertFalse(f.cli.ingest_removal(ret, f.iss.log))
        self.assertFalse(f.cli.ingest_retirement(rem, f.iss.log))
        self.assertFalse(f.check("o/root")["allow"])

    def test_arrival_order_does_not_decide_the_outcome(self):
        for order in ("removal-first", "retirement-first"):
            f = Feed()
            rem = f.iss.publish_removal(removal("o/root"))
            ret = f.iss.publish_retirement(retirement("o/root", rem["index"]))
            f.sync()
            steps = [(f.cli.ingest_removal, rem),
                     (f.cli.ingest_retirement, ret)]
            if order == "retirement-first":
                steps.reverse()
            for ingest, pub in steps:
                self.assertTrue(ingest(pub, f.iss.log), order)
            self.assertTrue(f.check("o/root")["allow"], order)

    def test_revision_scoped_removal_can_be_retired(self):
        f = Feed()
        pub = f.remove(removal("o/root", revisions=("v2",)))
        self.assertFalse(f.check("o/root", revision="v2")["allow"])
        self.assertTrue(f.retire("o/root", pub["index"]))
        self.assertTrue(f.check("o/root", revision="v2")["allow"])

    def test_retiring_the_wide_statement_restores_the_narrow_one(self):
        """Whole-artifact subsumes revision-scoped only while it is in force."""
        f = Feed()
        wide = f.remove(removal("o/root"))
        f.remove(removal("o/root", revisions=("v2",)))
        self.assertTrue(f.retire("o/root", wide["index"]))
        self.assertTrue(f.check("o/root", revision="v1")["allow"])
        self.assertFalse(f.check("o/root", revision="v2")["allow"])


class TestDescendantPolicy(unittest.TestCase):

    TREE = {"o/child": ["o/root"], "o/grandchild": ["o/child"]}

    def test_default_refuses_every_descendant(self):
        f = Feed(self.TREE)
        f.remove(removal("o/root", cls="malware"))
        verdict = f.check("o/grandchild")
        self.assertFalse(verdict["allow"])
        self.assertEqual(verdict["reason"], "revoked ancestor")

    def test_flag_lets_descendants_load_but_never_the_artifact_or_bytes(self):
        f = Feed(self.TREE, descendant_policy={"malware": "flag"})
        f.remove(removal("o/root", digest="sha256:payload", cls="malware"))
        self.assertFalse(f.check("o/root")["allow"])
        self.assertFalse(
            f.check("m/mirror", content_digest="sha256:payload")["allow"])
        verdict = f.check("o/grandchild")
        self.assertTrue(verdict["allow"])
        self.assertEqual(verdict["action"], "flag")
        self.assertEqual(verdict["root"], "o/root")

    def test_actions_are_chosen_per_class(self):
        tree = {"a/child": ["a/root"], "b/child": ["b/root"]}
        f = Feed(tree, descendant_policy={"malware": "flag", "rights": "warn",
                                          "policy": "refuse"})
        f.remove(removal("a/root", cls="rights"))
        f.remove(removal("b/root", cls="policy"))
        warned = f.check("a/child")
        self.assertTrue(warned["allow"])
        self.assertEqual(warned["action"], "warn")
        self.assertFalse(f.check("b/child")["allow"])

    def test_strictest_class_wins(self):
        two_roots = {"o/child": ["a/root", "b/root"]}
        f = Feed(two_roots, descendant_policy={"malware": "flag",
                                               "policy": "refuse"})
        f.remove(removal("a/root", cls="malware"))
        f.remove(removal("b/root", cls="policy"))
        self.assertFalse(f.check("o/child")["allow"])
        g = Feed(self.TREE, descendant_policy={"malware": "flag",
                                               "policy": "refuse"})
        g.remove(removal("o/root", cls="malware"))
        g.remove(removal("o/root", cls="policy"))
        self.assertFalse(g.check("o/child")["allow"])

    def test_unnamed_class_or_unknown_action_refuses(self):
        f = Feed(self.TREE, descendant_policy={"malware": "flag"})
        f.remove(removal("o/root", cls="rights"))
        self.assertFalse(f.check("o/child")["allow"])
        g = Feed(self.TREE, descendant_policy={"rights": "allow-everything"})
        g.remove(removal("o/root", cls="rights"))
        self.assertFalse(g.check("o/child")["allow"])

    def test_policy_reaches_revision_scoped_ancestors(self):
        f = Feed(self.TREE, descendant_policy={"malware": "flag"})
        f.remove(removal("o/root", revisions=("v1",), cls="malware"))
        self.assertTrue(f.check("o/child")["allow"])
        g = Feed(self.TREE)
        g.remove(removal("o/root", revisions=("v1",), cls="malware"))
        self.assertIn("revision granularity", g.check("o/child")["reason"])

    def test_retired_statement_stops_counting_toward_the_policy(self):
        f = Feed(self.TREE, descendant_policy={"malware": "flag",
                                               "policy": "refuse"})
        f.remove(removal("o/root", cls="malware"))
        strict = f.remove(removal("o/root", cls="policy"))
        self.assertFalse(f.check("o/child")["allow"])
        self.assertTrue(f.retire("o/root", strict["index"]))
        verdict = f.check("o/child")
        self.assertTrue(verdict["allow"])
        self.assertEqual(verdict["action"], "flag")


if __name__ == "__main__":
    unittest.main()
