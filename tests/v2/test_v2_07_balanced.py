"""GRAIL V2-07: deterministic fourth-leaf balanced expansion gate."""

import unittest
from unittest import mock

import numpy as np

from intraRag.v2.midlandPointer import (
    LeafVectorRecord,
    buildMidLandDotIndex,
    validateMidLandDotIndex,
)
from intraRag.v2.gravityAstar import GravityAstarConfig, buildBranchGeometries
from intraRag.v2.hardGatePruning import runHardGatePrunedSearch
from intraRag.v2.oddBtPilot import OddBtPilotStore
from intraRag.v2.balancedTree import (
    BalancedBurnReport,
    BalancedExpansionSnapshot,
    BalancedExpansionStore,
    branchScopedCacheKey,
)


def _unitVector(seed, dim):
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(dim).astype(np.float32)
    vector /= np.linalg.norm(vector).astype(np.float32)
    return vector.astype(np.float32, copy=False)


def _record(leafId, sourceId, seed, dim):
    return LeafVectorRecord(
        leafId=leafId,
        sourceId=sourceId,
        sourceSha256=f"{seed:064x}",
        vector=_unitVector(seed, dim),
    )


def _buildStore(dim):
    r1 = _record("r1_core", "src_r1", 101, dim)
    r2 = _record("r2_v1", "src_r2", 102, dim)
    r3 = _record("r3_compliance", "src_r3", 103, dim)
    r4Sales = _record("r4_sales", "src_r4", 104, dim)
    pilot = OddBtPilotStore(r1, r2, r3, expectedDim=dim)
    store = BalancedExpansionStore(
        m13Source=pilot,
        r2Record=r2,
        r4SalesRecord=r4Sales,
        expectedDim=dim,
    )
    return store, pilot, r1, r2, r3, r4Sales


def _snapshotState(snapshot):
    return (
        snapshot.generation,
        snapshot.m13BuildCount,
        snapshot.m24BuildCount,
        snapshot.m13ContentSha256,
        snapshot.m24ContentSha256,
    )


def _storeState(store):
    return (
        store.generation,
        store.m13BuildCount,
        store.m24BuildCount,
        store.m13ContentSha256,
        store.m24ContentSha256,
    )


def _resultLeafIds(result):
    if hasattr(result, "searchResult"):
        return list(result.searchResult.selectedLeafIds)
    if isinstance(result, dict):
        for key in ("rankedLeafIds", "leafIds", "hits", "results"):
            if key in result:
                return _resultLeafIds(result[key])
        return [result["leafId"]] if "leafId" in result else []
    for attr in ("rankedLeafIds", "leafIds", "selectedLeafIds", "hits", "results"):
        if hasattr(result, attr):
            return _resultLeafIds(getattr(result, attr))
    if hasattr(result, "leafId"):
        return [result.leafId]
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and not isinstance(result[1], (int, float))
    ):
        return _resultLeafIds(result[0])

    leafIds = []
    for hit in result:
        if isinstance(hit, str):
            leafIds.append(hit)
        elif isinstance(hit, dict):
            leafIds.append(hit.get("leafId"))
        elif isinstance(hit, (tuple, list)):
            leafIds.append(hit[0])
        else:
            leafIds.append(getattr(hit, "leafId", None))
    return leafIds


def _search(index, queryVector):
    geometries = buildBranchGeometries(index)
    return runHardGatePrunedSearch(
        queryVec=queryVector,
        index=index,
        geometries=geometries,
        obstacleFn=lambda q, n: True,
        cfg=GravityAstarConfig(
            cosThreshold=-1.0,
            coneRadius=10.0,
            maxHops=3,
            topK=2,
        ),
    )


class BalancedExpansionGateTest(unittest.TestCase):
    def test_01_balanced_n4_expansion_and_exact_leaf_coverage(self):
        expected = {"r1_core", "r2_v1", "r3_compliance", "r4_sales"}
        for dim in (4096, 16):
            with self.subTest(dim=dim):
                store, pilot, _r1, _r2, _r3, _r4 = _buildStore(dim)
                snap = store.snapshot()
                pilotSnap = pilot.snapshot()

                self.assertIsInstance(snap, BalancedExpansionSnapshot)
                self.assertEqual(snap.r2Record.vector.dtype, np.float32)
                self.assertEqual(snap.r4Record.vector.dtype, np.float32)
                self.assertEqual(snap.r2Record.vector.shape, (dim,))
                self.assertEqual(len(snap.activeLeafIds), 4)
                self.assertEqual(set(snap.activeLeafIds), expected)

                rootChildren = set(snap.activeIndex.nodes[snap.rootId].children)
                self.assertEqual(rootChildren, {snap.m13RootId, snap.m24RootId})
                self.assertNotIn("r2_v1", rootChildren)
                self.assertNotIn("r4_sales", rootChildren)
                self.assertEqual(
                    list(snap.activeIndex.nodes[snap.m13RootId].children),
                    sorted(("r1_core", "r3_compliance")),
                )
                self.assertEqual(
                    list(snap.activeIndex.nodes[snap.m24RootId].children),
                    sorted(("r2_v1", "r4_sales")),
                )

                leafNodes = [
                    node
                    for node in snap.activeIndex.nodes.values()
                    if not node.children
                ]
                self.assertEqual(
                    sorted(node.nodeId for node in leafNodes), sorted(expected)
                )
                self.assertEqual(sorted(snap.activeIndex.leaves), sorted(expected))
                validateMidLandDotIndex(snap.activeIndex)
                self.assertIs(
                    snap.activeIndex.nodes[snap.m13RootId],
                    pilotSnap.m13Index.nodes[snap.m13RootId],
                )

    def test_02_r4_burn_rebuilds_only_m24_and_preserves_m13_and_cache(self):
        store, _pilot, _r1, r2, _r3, _r4 = _buildStore(4096)
        initialSnap = store.snapshot()
        querySha256 = "a" * 64
        store.putCachedQuery(initialSnap.m13RootId, querySha256, "m13-cached")
        store.putCachedQuery(initialSnap.m24RootId, querySha256, "m24-cached")
        self.assertNotEqual(
            branchScopedCacheKey(
                initialSnap.m13RootId, initialSnap.m13ContentSha256, querySha256
            ),
            branchScopedCacheKey(
                initialSnap.m24RootId, initialSnap.m24ContentSha256, querySha256
            ),
        )

        r4V2 = _record("r4_v2", "src_r4_v2", 204, 4096)
        with mock.patch(
            "intraRag.v2.balancedTree.buildMidLandDotIndex",
            wraps=buildMidLandDotIndex,
        ) as mockedBuild:
            report = store.burnAndSwapR4(r4V2)

        self.assertIsInstance(report, BalancedBurnReport)
        self.assertEqual(mockedBuild.call_count, 1)
        call = mockedBuild.call_args
        leafRecords = call.kwargs.get("leafRecords")
        if leafRecords is None:
            leafRecords = call.args[1]
        self.assertEqual(
            [record.leafId for record in leafRecords], ["r2_v1", "r4_v2"]
        )
        self.assertEqual(report.m13Rebuilds, 0)
        self.assertEqual(report.m24Rebuilds, 1)
        self.assertEqual(report.m13HashBefore, report.m13HashAfter)
        self.assertNotEqual(report.m24HashBefore, report.m24HashAfter)
        self.assertIs(report.balancedShapeValid, True)
        self.assertEqual(report.danglingPointers, 0)

        snap = store.snapshot()
        self.assertNotIn("r4_sales", snap.activeIndex.leaves)
        self.assertNotIn("r4_sales", snap.activeIndex.nodes)
        self.assertIs(
            snap.activeIndex.nodes[snap.m13RootId],
            initialSnap.m13Index.nodes[initialSnap.m13RootId],
        )
        self.assertEqual(
            store.getCachedQuery(snap.m13RootId, querySha256), "m13-cached"
        )
        self.assertIsNone(store.getCachedQuery(snap.m24RootId, querySha256))

    def test_03_failed_publish_and_invalid_r4_preserve_existing_root(self):
        store, _pilot, _r1, _r2, _r3, _r4 = _buildStore(4096)
        beforeSnap = store.snapshot()
        beforeSnapshotState = _snapshotState(beforeSnap)
        beforeStoreState = _storeState(store)
        r4V3 = _record("r4_v3", "src_r4_v3", 304, 4096)

        with self.assertRaises(RuntimeError):
            store.burnAndSwapR4(r4V3, simulatePublishFailure=True)
        self.assertIs(store.snapshot(), beforeSnap)
        self.assertEqual(_snapshotState(store.snapshot()), beforeSnapshotState)
        self.assertEqual(_storeState(store), beforeStoreState)

        collidingR4 = _record("r1_core", "src_r4_collision", 305, 4096)
        with self.assertRaises(ValueError):
            store.burnAndSwapR4(collidingR4)
        self.assertIs(store.snapshot(), beforeSnap)
        self.assertEqual(_snapshotState(store.snapshot()), beforeSnapshotState)
        self.assertEqual(_storeState(store), beforeStoreState)

        wrongDimR4 = _record("r4_bad_dim", "src_r4_bad_dim", 306, 16)
        with self.assertRaises(ValueError):
            store.burnAndSwapR4(wrongDimR4)
        self.assertIs(store.snapshot(), beforeSnap)
        self.assertEqual(_snapshotState(store.snapshot()), beforeSnapshotState)
        self.assertEqual(_storeState(store), beforeStoreState)

    def test_04_r2_burn_and_end_to_end_astar_retrieval(self):
        store, _pilot, r1, _r2, _r3, _r4 = _buildStore(4096)
        r4V2 = _record("r4_v2", "src_r4_v2", 404, 4096)
        store.burnAndSwapR4(r4V2)

        r2V2 = _record("r2_v2", "src_r2_v2", 405, 4096)
        report = store.burnAndSwapR2(r2V2)
        self.assertIsInstance(report, BalancedBurnReport)
        self.assertEqual(report.m13Rebuilds, 0)
        self.assertEqual(report.m24Rebuilds, 1)

        finalSnap = store.snapshot()
        self.assertNotIn("r2_v1", finalSnap.activeIndex.leaves)
        self.assertNotIn("r2_v1", finalSnap.activeIndex.nodes)
        self.assertIn("r2_v2", finalSnap.activeLeafIds)
        validateMidLandDotIndex(finalSnap.activeIndex)
        self.assertIs(report.balancedShapeValid, True)
        self.assertEqual(report.danglingPointers, 0)

        for queryVector, expectedLeafId in (
            (r4V2.vector, "r4_v2"),
            (r1.vector, "r1_core"),
        ):
            with self.subTest(expectedLeafId=expectedLeafId):
                result = _search(finalSnap.activeIndex, queryVector)
                self.assertIn(expectedLeafId, _resultLeafIds(result))


if __name__ == "__main__":
    unittest.main()
