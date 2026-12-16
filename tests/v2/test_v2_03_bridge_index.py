import hashlib
import unittest

import numpy as np

from intraRag.v2.bridgeIndex import (
    BRIDGE_SCHEMA_VERSION,
    READ_ONLY_BRIDGE_ERROR,
    BridgeEdge,
    BranchSnapshotRef,
    ReadOnlyBridgeIndex,
    buildReadOnlyBridgeIndex,
    computeSnapshotSha256,
    lookupBridgeNeighbors,
    simulateTargetBurnWithDelta,
    validateBridgeIndex,
)
from intraRag.v2.midlandPointer import LeafVectorRecord, buildMidLandDotIndex
from intraRag.v2.topology import buildStrict2BodyBt

SOURCE_IDS = ("leaf-0", "leaf-1", "leaf-2")
TARGET_IDS = ("dst-d", "dst-b", "dst-e", "dst-a", "dst-c")
EXPECTED_TOP = ("dst-a", "dst-b", "dst-c")


def unit_vector(dim, axis=0, dtype=np.float32):
    vector = np.zeros(dim, dtype=dtype)
    vector[axis % dim] = 1.0
    vector.flags.writeable = False
    return vector


def build_source(dim):
    records = []
    for axis, leaf_id in enumerate(SOURCE_IDS):
        vector = unit_vector(dim, axis)
        digest = hashlib.sha256(vector.tobytes()).hexdigest()
        records.append(LeafVectorRecord(leaf_id, leaf_id, digest, vector))
    manifest = buildStrict2BodyBt([record.leafId for record in records])
    return buildMidLandDotIndex(manifest, records, expectedDim=dim)


def build_target(dim, replacement=None):
    rows = [
        unit_vector(dim) if replacement is None else np.array(replacement, copy=True)
        for _item_id in TARGET_IDS
    ]
    vectors = np.stack(rows, axis=0)
    vectors.flags.writeable = False
    return BranchSnapshotRef("target-base", "11" * 32, TARGET_IDS, vectors, 0)


def tripwire(*args, **kwargs):
    raise AssertionError("must not rebuild")


def group_by_source(edges):
    grouped = {}
    for edge in edges:
        grouped.setdefault(edge.srcId, []).append(edge)
    return {source_id: tuple(items) for source_id, items in grouped.items()}


def copy_bridge(bridge, edges=None, by_source=None, content_sha256=None):
    return ReadOnlyBridgeIndex(
        bridge.schemaVersion,
        bridge.topK,
        bridge.sourceSnapshotSha256,
        bridge.targetBaseSha256,
        bridge.edges if edges is None else tuple(edges),
        bridge.bySource if by_source is None else by_source,
        bridge.contentSha256 if content_sha256 is None else content_sha256,
    )


class TestV203BridgeIndex(unittest.TestCase):
    def test_sparse_top_k_ties_and_lookup(self):
        for dim in (16, 4096):
            with self.subTest(dim=dim):
                source, target = build_source(dim), build_target(dim)
                self.assertEqual(target.vectors.dtype, np.dtype(np.float32))
                self.assertFalse(target.vectors.flags.writeable)
                bridge = buildReadOnlyBridgeIndex(source, target, topK=3)
                self.assertEqual(bridge.schemaVersion, BRIDGE_SCHEMA_VERSION)
                pairs = []
                for source_id in SOURCE_IDS:
                    indexed = bridge.bySource[source_id]
                    neighbors = lookupBridgeNeighbors(bridge, source_id)
                    self.assertIsInstance(neighbors, tuple)
                    self.assertEqual(neighbors, indexed)
                    self.assertLessEqual(len(indexed), 3)
                    self.assertEqual(tuple(e.dstId for e in neighbors), EXPECTED_TOP)
                    self.assertTrue(all(e.score == neighbors[0].score for e in neighbors))
                    for edge in neighbors:
                        self.assertNotEqual(edge.srcId, edge.dstId)
                        pairs.append((edge.srcId, edge.dstId))
                self.assertEqual(pairs, sorted(set(pairs)))
                self.assertEqual(lookupBridgeNeighbors(bridge, "unknown"), ())
                rebuilt = buildReadOnlyBridgeIndex(source, target, topK=3)
                self.assertEqual(rebuilt.edges, bridge.edges)
                self.assertEqual(rebuilt.contentSha256, bridge.contentSha256)

    def test_read_only_and_builder_tripwire(self):
        bridge = buildReadOnlyBridgeIndex(
            build_source(16), build_target(16), topK=3, builderHook=tripwire
        )
        for method_name in ("mutatingHelper", "rebuild"):
            with self.subTest(method=method_name):
                with self.assertRaises(RuntimeError) as caught:
                    getattr(bridge, method_name)()
                self.assertIn(READ_ONLY_BRIDGE_ERROR, str(caught.exception))
        with self.assertRaises(RuntimeError):
            bridge.bySource["x"] = ()

    def test_burn_isolation(self):
        source, target = build_source(16), build_target(16)
        bridge = buildReadOnlyBridgeIndex(source, target, topK=3)
        pre_burn = computeSnapshotSha256(source)
        self.assertEqual(pre_burn, bridge.sourceSnapshotSha256)
        content_before, edges_before = bridge.contentSha256, bridge.edges
        delta = BranchSnapshotRef(
            "target-delta", "22" * 32, target.itemIds, target.vectors, 0
        )
        burned, summary = simulateTargetBurnWithDelta(
            source, bridge, pre_burn, delta, tripwire
        )
        self.assertEqual(burned.buildCount, 1)
        self.assertEqual(summary["sourceRebuildCount"], 0)
        self.assertIs(summary["sourceSha256Unchanged"], True)
        self.assertIs(summary["bridgeContentSha256Unchanged"], True)
        self.assertEqual(summary["preBurnSourceSha256"], summary["postBurnSourceSha256"])
        self.assertEqual(summary["preBurnSourceSha256"], pre_burn)
        self.assertEqual(computeSnapshotSha256(source), pre_burn)
        self.assertEqual(bridge.contentSha256, content_before)
        self.assertEqual(bridge.edges, edges_before)

    def test_fail_fast_rejection(self):
        source, target = build_source(16), build_target(16)
        with self.assertRaises(ValueError):
            buildReadOnlyBridgeIndex(source, target, topK=0)
        with self.assertRaises(ValueError):
            buildReadOnlyBridgeIndex(source, target, expectedSourceSha256="0" * 64)
        with self.assertRaises(ValueError):
            buildReadOnlyBridgeIndex(source, target, expectedTargetSha256="33" * 32)
        with self.assertRaises(ValueError):
            buildReadOnlyBridgeIndex(
                source, build_target(16, np.full(16, 2.0, dtype=np.float32))
            )
        with self.assertRaises(ValueError):
            buildReadOnlyBridgeIndex(
                source, build_target(16, unit_vector(16, dtype=np.float64))
            )

    def test_validate_rejects_tampering(self):
        bridge = buildReadOnlyBridgeIndex(build_source(16), build_target(16), topK=3)
        validateBridgeIndex(bridge, bridge.sourceSnapshotSha256, bridge.targetBaseSha256)
        first = bridge.edges[0]
        with self.assertRaises(ValueError):
            BridgeEdge(first.srcId, first.srcId, first.score, first.pairKey)
        self.assert_invalid(bridge, (first, first) + bridge.edges[1:])

        indices = [i for i, edge in enumerate(bridge.edges) if edge.srcId == first.srcId]
        low, high = (bridge.edges[index] for index in indices[:2])
        ascending = list(bridge.edges)
        ascending[indices[0]] = BridgeEdge(low.srcId, low.dstId, 0.1, low.pairKey)
        ascending[indices[1]] = BridgeEdge(high.srcId, high.dstId, 0.9, high.pairKey)
        self.assert_invalid(bridge, ascending)

        bad_content = ("0" if bridge.contentSha256[0] != "0" else "1") + bridge.contentSha256[1:]
        with self.assertRaises(ValueError):
            validateBridgeIndex(
                copy_bridge(bridge, content_sha256=bad_content),
                bridge.sourceSnapshotSha256,
                bridge.targetBaseSha256,
            )

    def assert_invalid(self, bridge, edges):
        with self.assertRaises(ValueError):
            candidate = copy_bridge(bridge, edges, group_by_source(edges))
            validateBridgeIndex(
                candidate, bridge.sourceSnapshotSha256, bridge.targetBaseSha256
            )


if __name__ == "__main__":
    unittest.main()