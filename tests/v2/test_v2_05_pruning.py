"""GRAIL V2-05 deterministic hard-gate pruning and provenance tests."""

import unittest

import numpy as np

from intraRag.v2.topology import buildStrict2BodyBt
from intraRag.v2.midlandPointer import LeafVectorRecord, buildMidLandDotIndex
from intraRag.v2.bridgeIndex import BranchSnapshotRef, buildReadOnlyBridgeIndex
from intraRag.v2.gravityAstar import GravityAstarConfig, buildBranchGeometries
from intraRag.v2.hardGatePruning import (
    ALLOWED_GATE_STATUSES,
    GateDecision,
    ProvenanceHop,
    ProvenanceChain,
    HardGatePrunedResult,
    evaluateHardGate,
    appendProvenanceHop,
    validateProvenanceChain,
    runHardGatePrunedSearch,
)


DIM = 4096
CFG = GravityAstarConfig(cosThreshold=-1.0, coneRadius=10.0, maxHops=3, topK=2)


def buildFixture():
    leafIds = tuple(f"leaf{i}" for i in range(4))
    vectors = np.eye(DIM, dtype=np.float32)[:4].copy()
    records = [
        LeafVectorRecord(
            leafId=leafId,
            sourceId=f"src{i}",
            sourceSha256="0" * 64,
            vector=vectors[i],
        )
        for i, leafId in enumerate(leafIds)
    ]
    tree = buildStrict2BodyBt(leafIds)
    index = buildMidLandDotIndex(tree, records, expectedDim=DIM)
    geometries = buildBranchGeometries(index)

    targetVecs = np.stack((vectors[3], vectors[2])).astype(np.float32, copy=False)
    targetRef = BranchSnapshotRef(
        branchId="target-base",
        snapshotSha256="1" * 64,
        itemIds=("dst0", "dst1"),
        vectors=targetVecs,
        buildCount=0,
    )
    bridge = buildReadOnlyBridgeIndex(index, targetRef, topK=1)

    query = np.zeros(DIM, dtype=np.float32)
    query[:4] = np.asarray([1.0, 0.75, 0.5, 0.25], dtype=np.float32)
    query /= np.linalg.norm(query)
    return index, geometries, bridge, query, dict(zip(leafIds, vectors))


def subtreeIds(index, rootId):
    nodeIds, leafIds = set(), set()
    stack = [rootId]
    while stack:
        nodeId = stack.pop()
        if nodeId in nodeIds:
            continue
        nodeIds.add(nodeId)
        node = index.nodes[nodeId]
        leafIds.update(getattr(node, "leafIds", ()) or ())
        stack.extend(getattr(node, "children", ()) or ())
    return nodeIds, leafIds


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class HardGatePruningGateTest(unittest.TestCase):
    def test_01_evaluate_hard_gate_fail_closed_and_readonly_query(self):
        query = np.ones(DIM, dtype=np.float32)
        query /= np.linalg.norm(query)
        self.assertTrue({"ALLOW", "BLOCK", "UNKNOWN", "ERROR"}.issubset(ALLOWED_GATE_STATUSES))

        cases = [
            (True, "ALLOW", True),
            (1, "ALLOW", True),
            (False, "BLOCK", False),
            (0, "BLOCK", False),
            ("BLOCK", "BLOCK", False),
            ("deny", "BLOCK", False),
            (None, "UNKNOWN", False),
            (float("nan"), "UNKNOWN", False),
            (np.nan, "UNKNOWN", False),
            ("UNKNOWN", "UNKNOWN", False),
            ({"status": "ALLOW", "x": float("nan")}, "UNKNOWN", False),
            ("random_text", "UNKNOWN", False),
            (42, "UNKNOWN", False),
            ("ERROR", "ERROR", False),
            ({"error": "fault"}, "ERROR", False),
            ({"err": "e"}, "ERROR", False),
            ({"fault": 1}, "ERROR", False),
            ({"failure": True}, "ERROR", False),
        ]
        for value, status, allowed in cases:
            with self.subTest(value=value):
                decision = evaluateHardGate(query, "gate0", lambda q, nodeId, v=value: v)
                self.assertIsInstance(decision, GateDecision)
                self.assertEqual(decision.nodeId, "gate0")
                self.assertEqual(decision.status, status)
                self.assertIs(decision.allowed, allowed)

        def raisingObstacle(q, nodeId):
            raise RuntimeError("deterministic obstacle fault")

        decision = evaluateHardGate(query, "gate0", raisingObstacle)
        self.assertEqual(decision.status, "ERROR")
        self.assertIs(decision.allowed, False)

        observed = {}

        def readonlyProbe(q, nodeId):
            observed["copy"] = q is not query
            observed["readonly"] = q.flags.writeable is False
            try:
                q[0] = 123.0
            except (TypeError, ValueError):
                observed["mutationBlocked"] = True
            return True

        decision = evaluateHardGate(query, "gate0", readonlyProbe)
        self.assertEqual(decision.status, "ALLOW")
        self.assertEqual(observed, {"copy": True, "readonly": True, "mutationBlocked": True})
        self.assertTrue(query.flags.writeable)
        self.assertNotEqual(float(query[0]), 123.0)

    def test_02_append_only_and_validate_provenance_chain(self):
        empty = ()
        h0 = ProvenanceHop(0, "root", None, "ALLOW")
        h1 = ProvenanceHop(1, "child", "root", "ALLOW")
        h2 = ProvenanceHop(2, "leaf", "child", "ALLOW")

        chain1 = appendProvenanceHop(empty, h0)
        chain2 = appendProvenanceHop(chain1, h1)
        chain3 = appendProvenanceHop(chain2, h2)
        self.assertIsInstance(chain1, tuple)
        self.assertEqual(empty, ())
        self.assertEqual(chain1, (h0,))
        self.assertEqual(chain2, (h0, h1))
        self.assertEqual(chain3, (h0, h1, h2))
        self.assertIsInstance(chain3, tuple)

        badAppends = [
            ("nonAllow", chain2, ("bad-hop",)),
            ("cycle", chain2, ProvenanceHop(2, "child", "root", "ALLOW")),
            ("nonMonotonic", chain2, ProvenanceHop(1, "leaf", "child", "ALLOW")),
            ("listChain", [], h0),
            ("nonHop", chain1, "not-a-hop"),
        ]
        with self.subTest(label="nonAllowHop"):
            with self.assertRaises(ValueError):
                ProvenanceHop(2, "leaf", "child", "BLOCK")
        for label, chain, hop in badAppends:
            with self.subTest(label=label):
                with self.assertRaises((TypeError, ValueError)):
                    appendProvenanceHop(chain, hop)

        allowed = {"root", "child", "leaf", "orphan"}
        self.assertTrue(validateProvenanceChain(chain3, allowed, set(), rootId="root"))
        self.assertFalse(validateProvenanceChain(chain3, allowed, set(), rootId="other"))
        self.assertFalse(
            validateProvenanceChain(
                (ProvenanceHop(0, "root", "ghost", "ALLOW"),), allowed, set()
            )
        )
        self.assertFalse(
            validateProvenanceChain(
                (h0, ProvenanceHop(1, "leaf", "orphan", "ALLOW")), allowed, set()
            )
        )
        self.assertFalse(validateProvenanceChain((), allowed, set()))
        self.assertFalse(validateProvenanceChain(chain3, allowed, {"child"}))
        self.assertFalse(validateProvenanceChain(chain3, allowed - {"leaf"}, set()))
        self.assertFalse(
            validateProvenanceChain(
                (h0, ProvenanceHop(1, "child", None, "ALLOW")), allowed, set()
            )
        )
        self.assertFalse(
            validateProvenanceChain(
                (h0, h1, ProvenanceHop(2, "leaf", "ghost", "ALLOW")), allowed, set()
            )
        )

    def test_03_root_blocked_zero_expansion_and_stage_fail_closed(self):
        index, geometries, bridge, query, _ = buildFixture()
        cases = [
            ("false", lambda q, nodeId: False),
            ("unknown", lambda q, nodeId: "UNKNOWN"),
            ("error", lambda q, nodeId: (_ for _ in ()).throw(RuntimeError("boom"))),
        ]
        for label, obstacle in cases:
            with self.subTest(label=label):
                calls = []

                def countingObstacle(q, nodeId, fn=obstacle):
                    calls.append(nodeId)
                    return fn(q, nodeId)

                result = runHardGatePrunedSearch(
                    query, index, geometries, countingObstacle, bridge=bridge, cfg=CFG
                )
                self.assertIsInstance(result, HardGatePrunedResult)
                self.assertEqual(result.searchResult.visitedCount, 0)
                self.assertEqual(result.searchResult.trace, ())
                self.assertEqual(result.searchResult.selectedLeafIds, ())
                self.assertIs(result.provenance.isValid, False)
                self.assertIs(result.stageAFailClosed, True)
                self.assertIs(result.stageCFailClosed, True)
                self.assertIs(result.provenance.stageAPassed, False)
                self.assertIs(result.provenance.stageCPassed, False)
                self.assertEqual(result.provenance.blockedNodes, (index.rootId,))
                self.assertEqual(calls, [index.rootId])

    def test_04_intermediate_pruning_post_prune_zero_and_independent_oracle(self):
        index, geometries, _, query, vectors = buildFixture()
        leftId, rightId = index.nodes[index.rootId].children
        nodeIds, leafIds = subtreeIds(index, rightId)
        blockedSubtree = nodeIds | leafIds
        calledNodes = set()

        def obstacle(q, nodeId):
            calledNodes.add(nodeId)
            return False if nodeId == rightId else True

        cfg = GravityAstarConfig(cosThreshold=-1.0, coneRadius=10.0, maxHops=3, topK=2)
        result = runHardGatePrunedSearch(
            query, index, geometries, obstacle, bridge=None, cfg=cfg
        )

        traceIds = {step.nodeId for step in result.searchResult.trace}
        selected = set(result.searchResult.selectedLeafIds)
        provenanceNodes = set(result.provenance.nodeIds)
        self.assertEqual(blockedSubtree & traceIds, set())
        self.assertEqual(blockedSubtree & selected, set())
        self.assertEqual(blockedSubtree & provenanceNodes, set())
        self.assertEqual((blockedSubtree - {rightId}) & calledNodes, set())
        self.assertGreater(result.searchResult.prunedCount, 0)
        self.assertIn(rightId, result.prunedNodeIds)

        reachable = set(index.nodes[leftId].leafIds)
        oracleTopK = tuple(
            sorted(reachable, key=lambda leafId: (-cosine(query, vectors[leafId]), leafId))[
                : cfg.topK
            ]
        )
        self.assertEqual(result.searchResult.selectedLeafIds, oracleTopK)
        self.assertIs(result.provenance.isValid, True)
        self.assertIs(result.provenance.stageAPassed, True)
        self.assertIs(result.provenance.stageCPassed, True)

    def test_05_intermediate_unknown_or_error_propagates_stage_ac_fail_closed(self):
        index, geometries, bridge, query, _ = buildFixture()
        leftId, _ = index.nodes[index.rootId].children
        nodeIds, leafIds = subtreeIds(index, leftId)
        blockedSubtree = nodeIds | leafIds
        fault = RuntimeError("deterministic branch fault")
        cases = [("nan", float("nan")), ("unknown", "UNKNOWN"), ("error", fault)]

        for label, value in cases:
            with self.subTest(label=label):
                def obstacle(q, nodeId, blocked=value):
                    if nodeId != leftId:
                        return True
                    if isinstance(blocked, BaseException):
                        raise blocked
                    return blocked

                result = runHardGatePrunedSearch(
                    query, index, geometries, obstacle, bridge=bridge, cfg=CFG
                )
                traceIds = {step.nodeId for step in result.searchResult.trace}
                selected = set(result.searchResult.selectedLeafIds)
                provenanceNodes = set(result.provenance.nodeIds)
                self.assertEqual(blockedSubtree & traceIds, set())
                self.assertEqual(blockedSubtree & selected, set())
                self.assertEqual(blockedSubtree & provenanceNodes, set())
                self.assertIs(result.stageAFailClosed, True)
                self.assertIs(result.stageCFailClosed, True)
                self.assertIs(result.provenance.stageAPassed, False)
                self.assertIs(result.provenance.stageCPassed, False)


if __name__ == "__main__":
    unittest.main()