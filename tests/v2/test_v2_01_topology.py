"""V2-01 gate tests for deterministic strict 2-body topology manifests."""

from __future__ import annotations

import random
import unittest
from collections import Counter
from dataclasses import replace

from intraRag.v2.topology import (
    SCHEMA_VERSION,
    StrictBtNode,
    buildStrict2BodyBt,
    deserializeBtManifest,
    serializeBtManifest,
    validateStrictBtManifest,
)


class TestV201Topology(unittest.TestCase):
    """Exercise V2-01 build, invariance, round-trip, and rejection gates."""

    def _assertValidTreeInvariants(self, manifest, expectedLeafIds):
        expectedLeafOrder = tuple(sorted(expectedLeafIds))
        validateStrictBtManifest(manifest)

        self.assertEqual(manifest.schemaVersion, SCHEMA_VERSION)
        self.assertEqual(manifest.leafOrder, expectedLeafOrder)
        self.assertEqual(
            manifest.nodes[manifest.rootId].leafIds,
            expectedLeafOrder,
        )

        pairKeys = set()
        leafNodeIds = []

        for nodeId, node in manifest.nodes.items():
            if not node.children:
                self.assertIsNone(node.pairKey)
                self.assertEqual(node.leafIds, (nodeId,))
                leafNodeIds.append(nodeId)
                continue

            self.assertEqual(len(node.children), 2)
            self.assertEqual(len(set(node.children)), 2)
            self.assertEqual(node.children, tuple(sorted(node.children)))

            leftId, rightId = node.children
            self.assertNotEqual(leftId, rightId)
            self.assertNotEqual(node.pairKey, f"{leftId}|{leftId}")
            self.assertNotEqual(node.pairKey, f"{rightId}|{rightId}")

            expectedPairKey = f"{leftId}|{rightId}"
            self.assertEqual(node.pairKey, expectedPairKey)
            self.assertNotIn(node.pairKey, pairKeys)
            pairKeys.add(node.pairKey)

            leftLeaves = manifest.nodes[leftId].leafIds
            rightLeaves = manifest.nodes[rightId].leafIds
            self.assertEqual(
                node.leafIds,
                tuple(sorted(leftLeaves + rightLeaves)),
            )

        self.assertCountEqual(leafNodeIds, expectedLeafIds)
        self.assertEqual(len(leafNodeIds), len(expectedLeafIds))
        self.assertEqual(tuple(sorted(leafNodeIds)), manifest.leafOrder)

    def _assertInvalidManifestRejected(self, manifest):
        with self.assertRaises(ValueError):
            validateStrictBtManifest(manifest)

        serialized = serializeBtManifest(manifest)
        with self.assertRaises(ValueError):
            deserializeBtManifest(serialized)

    def _replaceNode(self, manifest, nodeId, **changes):
        nodes = dict(manifest.nodes)
        nodes[nodeId] = replace(nodes[nodeId], **changes)
        return replace(manifest, nodes=nodes)

    def test_build_strict_2_body_bt_all_sizes(self):
        for n in range(2, 9):
            with self.subTest(n=n):
                leafIds = [f"leaf-{index:02d}" for index in range(n)]
                manifest = buildStrict2BodyBt(leafIds)
                self._assertValidTreeInvariants(manifest, leafIds)

    def test_odd_leaf_counts_have_bye_and_preserve_leaf_multiset(self):
        for n in (3, 5, 7):
            with self.subTest(n=n):
                leafIds = [f"leaf-{index:02d}" for index in range(n)]
                manifest = buildStrict2BodyBt(leafIds)
                root = manifest.nodes[manifest.rootId]

                self.assertTrue(
                    any(node.bye for node in manifest.nodes.values())
                )
                self.assertEqual(Counter(root.leafIds), Counter(leafIds))
                self.assertEqual(root.leafIds, tuple(sorted(leafIds)))

    def test_input_permutation_invariance(self):
        rng = random.Random(20260309)

        for n in range(2, 9):
            leafIds = [f"leaf-{index:02d}" for index in range(n)]
            baseline = buildStrict2BodyBt(leafIds)

            shuffled = list(leafIds)
            rng.shuffle(shuffled)
            if shuffled == leafIds:
                shuffled.reverse()

            variants = {
                "reversed": buildStrict2BodyBt(list(reversed(leafIds))),
                "shuffled": buildStrict2BodyBt(shuffled),
            }
            for label, manifest in variants.items():
                with self.subTest(n=n, permutation=label):
                    self.assertEqual(
                        manifest.contentSha256,
                        baseline.contentSha256,
                    )
                    self.assertEqual(manifest.nodes, baseline.nodes)

    def test_serialization_round_trip(self):
        for n in range(2, 9):
            with self.subTest(n=n):
                leafIds = [f"leaf-{index:02d}" for index in range(n)]
                manifest = buildStrict2BodyBt(leafIds)
                serialized = serializeBtManifest(manifest)
                restored = deserializeBtManifest(serialized)

                self.assertEqual(restored, manifest)
                self.assertEqual(
                    restored.contentSha256,
                    manifest.contentSha256,
                )
                self.assertEqual(serializeBtManifest(restored), serialized)

    def test_invalid_leaf_counts(self):
        for n in (0, 1, 9):
            with self.subTest(n=n):
                leafIds = [f"leaf-{index:02d}" for index in range(n)]
                with self.assertRaises(ValueError):
                    buildStrict2BodyBt(leafIds)

    def test_duplicate_leaf_ids_rejected(self):
        cases = (
            ["leaf-00", "leaf-00"],
            ["leaf-00", "leaf-01", "leaf-00"],
        )
        for leafIds in cases:
            with self.subTest(leafIds=leafIds):
                with self.assertRaises(ValueError):
                    buildStrict2BodyBt(leafIds)

    def test_blank_or_whitespace_padded_leaf_ids_rejected(self):
        cases = (
            ["", "leaf-01"],
            ["   ", "leaf-01"],
            ["\t", "leaf-01"],
            [" leaf-00", "leaf-01"],
            ["leaf-00 ", "leaf-01"],
            ["  leaf-00\t", "leaf-01"],
        )
        for leafIds in cases:
            with self.subTest(leafIds=leafIds):
                with self.assertRaises(ValueError):
                    buildStrict2BodyBt(leafIds)

    def test_tampered_content_sha256_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        tamperedHash = "0" * 64
        if tamperedHash == manifest.contentSha256:
            tamperedHash = "1" * 64
        tampered = replace(manifest, contentSha256=tamperedHash)

        self._assertInvalidManifestRejected(tampered)

    def test_self_pair_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        root = manifest.nodes[manifest.rootId]
        leafId = root.children[0]
        selfPaired = self._replaceNode(
            manifest,
            root.nodeId,
            children=(leafId, leafId),
            leafIds=(leafId, leafId),
            pairKey=f"{leafId}|{leafId}",
        )

        self._assertInvalidManifestRejected(selfPaired)

    def test_duplicate_pair_key_rejected(self):
        manifest = buildStrict2BodyBt(
            [f"leaf-{index:02d}" for index in range(4)]
        )
        source = next(
            node
            for node in manifest.nodes.values()
            if node.children and node.parentId is not None
        )
        duplicate = replace(source, nodeId="duplicatePair")
        nodes = dict(manifest.nodes)
        nodes[duplicate.nodeId] = duplicate
        malformed = replace(manifest, nodes=nodes)

        self._assertInvalidManifestRejected(malformed)

    def test_non_canonical_child_order_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        root = manifest.nodes[manifest.rootId]
        leftId, rightId = root.children
        malformed = self._replaceNode(
            manifest,
            root.nodeId,
            children=(rightId, leftId),
            pairKey=f"{rightId}|{leftId}",
        )

        self._assertInvalidManifestRejected(malformed)

    def test_cycle_rejected(self):
        manifest = buildStrict2BodyBt(
            [f"leaf-{index:02d}" for index in range(4)]
        )
        cyclicNode = next(
            node
            for node in manifest.nodes.values()
            if node.children and node.parentId is not None
        )
        childId = cyclicNode.children[0]
        children = tuple(sorted((cyclicNode.nodeId, childId)))
        malformed = self._replaceNode(
            manifest,
            cyclicNode.nodeId,
            children=children,
            leafIds=tuple(
                sorted(cyclicNode.leafIds + manifest.nodes[childId].leafIds)
            ),
            pairKey=f"{children[0]}|{children[1]}",
        )

        self._assertInvalidManifestRejected(malformed)

    def test_missing_child_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        root = manifest.nodes[manifest.rootId]
        presentId = root.children[0]
        missingId = "missing"
        children = tuple(sorted((presentId, missingId)))
        malformed = self._replaceNode(
            manifest,
            root.nodeId,
            children=children,
            leafIds=children,
            pairKey=f"{children[0]}|{children[1]}",
        )

        self._assertInvalidManifestRejected(malformed)

    def test_unreachable_node_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        ghost = StrictBtNode(
            nodeId="ghost",
            parentId=None,
            children=(),
            leafIds=("ghost",),
            bye=False,
            pairKey=None,
        )
        nodes = dict(manifest.nodes)
        nodes[ghost.nodeId] = ghost
        malformed = replace(
            manifest,
            nodes=nodes,
            leafOrder=tuple(sorted(manifest.leafOrder + (ghost.nodeId,))),
        )

        self._assertInvalidManifestRejected(malformed)

    def test_invalid_schema_version_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        malformed = replace(manifest, schemaVersion="v1.0")

        self._assertInvalidManifestRejected(malformed)


if __name__ == "__main__":
    unittest.main()
