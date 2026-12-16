import threading
import unittest
from unittest import mock

import numpy as np

from intraRag.v2.gravityAstar import GravityAstarConfig, buildBranchGeometries
from intraRag.v2.hardGatePruning import runHardGatePrunedSearch
from intraRag.v2.midlandPointer import LeafVectorRecord, validateMidLandDotIndex
from intraRag.v2.oddBtPilot import (
    OddBtPilotStore,
    ingestComplianceLeaf,
)


def _vector(dim, primary, secondary=None):
    vec = np.zeros(dim, dtype=np.float32)
    vec[primary % dim] = 1.0
    if secondary is not None:
        vec[secondary % dim] = 0.35
    vec /= np.linalg.norm(vec)
    return vec.astype(np.float32, copy=False)


def _record(leafId, sourceId, shaChar, vector):
    return LeafVectorRecord(
        leafId=leafId,
        sourceId=sourceId,
        sourceSha256=shaChar * 64,
        vector=vector,
    )


def _containsLeaf(value, leafId, seen=None):
    if isinstance(value, str):
        return value == leafId
    if value is None or isinstance(value, (bool, int, float, bytes, np.ndarray)):
        return False
    if seen is None:
        seen = set()
    objectId = id(value)
    if objectId in seen:
        return False
    seen.add(objectId)
    if isinstance(value, dict):
        return any(
            _containsLeaf(key, leafId, seen)
            or _containsLeaf(item, leafId, seen)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_containsLeaf(item, leafId, seen) for item in value)
    if hasattr(value, "__dict__") and _containsLeaf(vars(value), leafId, seen):
        return True
    slots = getattr(type(value), "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    for slot in slots:
        if hasattr(value, slot) and _containsLeaf(
            getattr(value, slot), leafId, seen
        ):
            return True
    return leafId in repr(value)


class OddBtPilotGateTest(unittest.TestCase):
    def _records(self, dim):
        r1 = _record("r1_core", "src_r1", "1", _vector(dim, 0))
        r2 = _record("r2_v1", "src_r2_v1", "2", _vector(dim, 1))
        r3 = _record(
            "r3_compliance", "src_r3", "3", _vector(dim, 2, secondary=3)
        )
        r3 = ingestComplianceLeaf(r3, expectedDim=dim)
        return r1, r2, r3

    def _newR2(self, leafId, dim, ordinal):
        return _record(
            leafId,
            "src_" + leafId,
            format(ordinal % 16, "x"),
            _vector(dim, ordinal + 3, secondary=ordinal + 5),
        )

    def _search(self, snap, queryVector):
        return runHardGatePrunedSearch(
            queryVec=queryVector,
            index=snap.activeIndex,
            geometries=buildBranchGeometries(snap.activeIndex),
            obstacleFn=lambda q, n: True,
            cfg=GravityAstarConfig(
                cosThreshold=-1.0,
                coneRadius=10.0,
                maxHops=3,
                topK=1,
            ),
        )

    def _assertSearchRetrieves(self, result, leafId):
        self.assertTrue(
            _containsLeaf(result, leafId),
            "search result does not contain %s: %r" % (leafId, result),
        )

    def test_01_ingest_and_odd_bt_n3_shape_and_coverage(self):
        for dim in (4096, 16):
            with self.subTest(dim=dim):
                r1, r2, r3 = self._records(dim)
                self.assertEqual(r3.vector.dtype, np.float32)
                self.assertEqual(r3.vector.shape, (dim,))

                wrongDim = 16 if dim == 4096 else 8
                invalid = _record(
                    "r3_invalid",
                    "src_invalid",
                    "4",
                    _vector(wrongDim, 1),
                )
                with self.assertRaises(ValueError):
                    ingestComplianceLeaf(invalid, expectedDim=dim)

                duplicate = _record(
                    "r1_core", "src_duplicate", "5", _vector(dim, 4)
                )
                with self.assertRaises(ValueError):
                    OddBtPilotStore(
                        r1, duplicate, r3, expectedDim=dim
                    )

                store = OddBtPilotStore(
                    r1, r2, r3, expectedDim=dim
                )
                snap = store.snapshot()
                self.assertEqual(len(snap.activeLeafIds), 3)
                self.assertEqual(
                    set(snap.activeLeafIds),
                    {"r1_core", "r2_v1", "r3_compliance"},
                )

                m13RootId = snap.m13Index.rootId
                self.assertEqual(
                    snap.m13Index.nodes[m13RootId].children,
                    tuple(sorted(("r1_core", "r3_compliance"))),
                )
                activeRootId = snap.activeIndex.rootId
                self.assertEqual(
                    snap.activeIndex.nodes[activeRootId].children,
                    tuple(sorted((m13RootId, "r2_v1"))),
                )
                self.assertIs(
                    snap.activeIndex.manifest.nodes["r2_v1"].bye, True
                )
                self.assertIs(
                    snap.activeIndex.nodes[m13RootId],
                    snap.m13Index.nodes[m13RootId],
                )
                validateMidLandDotIndex(snap.activeIndex)
                for nodeId in snap.activeIndex.nodes:
                    resolved = snap.activeIndex.resolveAnchorLeaf(nodeId)
                    self.assertIn(resolved.leafId, snap.activeLeafIds)

    def test_02_r2_burn_and_swap_zero_m13_rebuilds_and_zero_dangling(self):
        r1, r2v1, r3 = self._records(4096)
        store = OddBtPilotStore(
            r1, r2v1, r3, expectedDim=4096
        )
        initialHash = store.m13ContentSha256
        self.assertEqual(store.m13BuildCount, 1)
        self.assertEqual(store.generation, 1)
        self.assertIsInstance(initialHash, str)

        replacements = (
            self._newR2("r2_v2", 4096, 1),
            self._newR2("r2_v3", 4096, 2),
        )
        reports = []
        with mock.patch(
            "intraRag.v2.oddBtPilot.buildMidLandDotIndex",
            side_effect=AssertionError("M13 must never rebuild"),
        ):
            for offset, replacement in enumerate(replacements, start=1):
                report = store.burnAndSwapR2(replacement)
                reports.append(report)
                snap = store.snapshot()
                self.assertEqual(report.generationBefore, offset)
                self.assertEqual(report.generationAfter, offset + 1)
                self.assertEqual(snap.generation, offset + 1)
                self.assertEqual(report.m13Rebuilds, 0)
                self.assertEqual(report.m13HashBefore, initialHash)
                self.assertEqual(report.m13HashAfter, initialHash)
                self.assertEqual(report.danglingPointers, 0)
                self.assertIs(report.previousR2Reachable, False)
                self.assertIs(report.shapeValid, True)
                self.assertEqual(
                    report.currentR2LeafId, replacement.leafId
                )
                validateMidLandDotIndex(snap.activeIndex)

        self.assertEqual(store.generation, 3)
        self.assertEqual(store.m13BuildCount, 1)
        self.assertEqual(store.m13ContentSha256, initialHash)
        finalSnap = store.snapshot()
        for oldLeafId in ("r2_v1", "r2_v2"):
            self.assertNotIn(oldLeafId, finalSnap.activeIndex.leaves)
            self.assertNotIn(oldLeafId, finalSnap.activeIndex.nodes)
        self.assertIn("r2_v3", finalSnap.activeIndex.leaves)
        self.assertEqual(len(reports), 2)

    def test_03_failed_burn_staging_preserves_live_root_and_m13(self):
        r1, r2, r3 = self._records(4096)
        store = OddBtPilotStore(r1, r2, r3, expectedDim=4096)
        invalidRecords = (
            _record(
                "r1_core", "src_collision_r1", "6", _vector(4096, 6)
            ),
            _record(
                "r3_compliance",
                "src_collision_r3",
                "7",
                _vector(4096, 7),
            ),
            _record(
                "r2_wrong_dim",
                "src_wrong_dim",
                "8",
                _vector(16, 8),
            ),
        )

        for invalid in invalidRecords:
            with self.subTest(leafId=invalid.leafId):
                beforeSnap = store.snapshot()
                generation = store.generation
                rootId = beforeSnap.rootId
                r2LeafId = beforeSnap.r2LeafId
                m13Hash = beforeSnap.m13ContentSha256
                with self.assertRaises(ValueError):
                    store.burnAndSwapR2(invalid)
                self.assertIs(store.snapshot(), beforeSnap)
                self.assertEqual(store.generation, generation)
                self.assertEqual(store.snapshot().rootId, rootId)
                self.assertEqual(store.snapshot().r2LeafId, r2LeafId)
                self.assertEqual(
                    store.snapshot().m13ContentSha256, m13Hash
                )

    def test_04_concurrent_readers_epoch_consistency_and_search_integration(self):
        r1, r2, r3 = self._records(4096)
        store = OddBtPilotStore(r1, r2, r3, expectedDim=4096)
        initialSnap = store.snapshot()
        initialHash = initialSnap.m13ContentSha256
        self._assertSearchRetrieves(
            self._search(initialSnap, r3.vector), "r3_compliance"
        )

        stop = threading.Event()
        started = threading.Event()
        errors = []
        readCount = 0

        def reader():
            nonlocal readCount
            try:
                while not stop.is_set():
                    def consistentRead(snap):
                        if snap.r2LeafId not in snap.activeIndex.leaves:
                            raise AssertionError("active R2 leaf is unreachable")
                        if len(snap.activeLeafIds) != 3:
                            raise AssertionError("active leaf count left N=3")
                        if (
                            snap.m13Index.rootId
                            not in snap.activeIndex.nodes
                        ):
                            raise AssertionError("frozen M13 root is unreachable")
                        return (
                            snap.generation,
                            snap.r2LeafId,
                            snap.m13Index.rootId,
                        )

                    epoch, payload = store.readConsistent(consistentRead)
                    if epoch != payload[0]:
                        raise AssertionError("reader observed mixed epochs")
                    readCount += 1
                    started.set()
            except BaseException as exc:
                errors.append(exc)
                started.set()

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        self.assertTrue(started.wait(timeout=5))
        finalR2 = None
        try:
            for ordinal in range(1, 6):
                leafId = "r2_final" if ordinal == 5 else "r2_swap_%d" % ordinal
                finalR2 = self._newR2(leafId, 4096, ordinal + 8)
                report = store.burnAndSwapR2(finalR2)
                self.assertIs(report.shapeValid, True)
        finally:
            stop.set()
            thread.join(timeout=5)

        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertGreaterEqual(readCount, 1)
        self.assertEqual(store.generation, 6)
        self.assertEqual(store.m13BuildCount, 1)
        self.assertEqual(store.m13ContentSha256, initialHash)

        finalSnap = store.snapshot()
        self.assertEqual(finalSnap.r2LeafId, "r2_final")
        self._assertSearchRetrieves(
            self._search(finalSnap, r3.vector), "r3_compliance"
        )
        self._assertSearchRetrieves(
            self._search(finalSnap, finalR2.vector), "r2_final"
        )
        validateMidLandDotIndex(finalSnap.activeIndex)


if __name__ == "__main__":
    unittest.main()
