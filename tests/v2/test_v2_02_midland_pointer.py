"""V2-02 gate tests for MidLand Dot pointer roots over strict tournaments."""

from __future__ import annotations

import copy
import hashlib
import math
import unittest
from dataclasses import replace

import numpy as np

from intraRag.v2.midlandPointer import (
    EXPECTED_DIM,
    LeafVectorRecord,
    MidLandDotIndex,
    buildMidLandDotIndex,
    validateMidLandDotIndex,
)
from intraRag.v2.topology import buildStrict2BodyBt


class MidLandPointerHelpers:
    """Shared deterministic vector, provenance, and record builders."""

    @staticmethod
    def leafIds(n):
        return [f"leaf-{index:02d}" for index in range(n)]

    @staticmethod
    def sha256(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def sourceIdFor(self, leafId):
        return f"source:{leafId}"

    def sourceShaFor(self, leafId):
        return self.sha256(self.sourceIdFor(leafId))

    def randomUnitVectors(self, leafIds, dim, seed):
        rng = np.random.default_rng(seed)
        vectors = {}
        for leafId in leafIds:
            raw = rng.standard_normal(dim).astype(np.float32)
            norm = float(np.linalg.norm(raw.astype(np.float64)))
            vectors[leafId] = np.array(
                raw / norm, dtype=np.float32, order="C", copy=True
            )
        return vectors

    @staticmethod
    def basisVectors(leafIds, dim):
        vectors = {}
        for index, leafId in enumerate(leafIds):
            vector = np.zeros(dim, dtype=np.float32)
            vector[index] = 1.0
            vectors[leafId] = vector
        return vectors

    def makeRecords(self, manifest, vectors):
        return [
            LeafVectorRecord(
                leafId=leafId,
                sourceId=self.sourceIdFor(leafId),
                sourceSha256=self.sourceShaFor(leafId),
                vector=vectors[leafId],
            )
            for leafId in manifest.leafOrder
        ]

    def buildIndex(self, n, dim, seed=20260310, vectors=None):
        manifest = buildStrict2BodyBt(self.leafIds(n))
        if vectors is None:
            vectors = self.randomUnitVectors(manifest.leafOrder, dim, seed)
        records = self.makeRecords(manifest, vectors)
        index = buildMidLandDotIndex(manifest, records, expectedDim=dim)
        return manifest, vectors, records, index


class TestV202MidLandPointerDimensions(MidLandPointerHelpers, unittest.TestCase):
    """Build N=3 and N=4 at production and lightweight dimensions."""

    def test_production_dim_4096_for_n3_and_n4(self):
        for n in (3, 4):
            with self.subTest(n=n):
                manifest, vectors, _, index = self.buildIndex(n, EXPECTED_DIM)

                self.assertIsInstance(index, MidLandDotIndex)
                self.assertEqual(index.dim, EXPECTED_DIM)
                self.assertEqual(index.rootId, manifest.rootId)
                self.assertEqual(set(index.nodes), set(manifest.nodes))
                self.assertEqual(set(index.leaves), set(manifest.leafOrder))
                validateMidLandDotIndex(index)

                for leafId in manifest.leafOrder:
                    leafVector = index.leaves[leafId].vector
                    self.assertEqual(leafVector.dtype, np.float32)
                    self.assertEqual(leafVector.shape, (EXPECTED_DIM,))
                    self.assertFalse(leafVector.flags.writeable)
                    self.assertEqual(
                        leafVector.tobytes(), vectors[leafId].tobytes()
                    )

    def test_small_dim_8_for_n3_and_n4(self):
        for n in (3, 4):
            with self.subTest(n=n):
                _, _, _, index = self.buildIndex(n, 8)

                self.assertEqual(index.dim, 8)
                validateMidLandDotIndex(index)
                for node in index.nodes.values():
                    self.assertEqual(node.muC.shape, (8,))
                    self.assertEqual(node.muC.dtype, np.float32)
                    self.assertFalse(node.muC.flags.writeable)


class TestV202MidLandPointerMath(MidLandPointerHelpers, unittest.TestCase):
    """Exercise orthogonal sums and deterministic cosine tie-breaking."""

    def test_orthogonal_basis_sums_for_n3_and_n4(self):
        for n in (3, 4):
            with self.subTest(n=n):
                manifest = buildStrict2BodyBt(self.leafIds(n))
                vectors = self.basisVectors(manifest.leafOrder, 8)
                records = self.makeRecords(manifest, vectors)
                index = buildMidLandDotIndex(
                    manifest, records, expectedDim=8
                )
                validateMidLandDotIndex(index)

                expectedMu = np.zeros(8, dtype=np.float32)
                expectedMu[:n] = np.float32(1.0 / math.sqrt(n))
                root = index.nodes[index.rootId]
                self.assertTrue(
                    np.allclose(root.muC, expectedMu, rtol=0.0, atol=1e-7)
                )

                for node in index.nodes.values():
                    self.assertEqual(node.anchorLeafPtr, min(node.leafIds))

    def test_symmetric_unit_leaves_tie_break_to_lowest_leaf_id(self):
        manifest = buildStrict2BodyBt(["leaf-b", "leaf-a"])
        component = np.float32(1.0 / math.sqrt(2.0))

        lower = np.zeros(8, dtype=np.float32)
        lower[0] = component
        lower[1] = component
        upper = np.zeros(8, dtype=np.float32)
        upper[0] = component
        upper[1] = -component

        vectors = {"leaf-a": lower, "leaf-b": upper}
        records = self.makeRecords(manifest, vectors)
        index = buildMidLandDotIndex(manifest, records, expectedDim=8)
        validateMidLandDotIndex(index)

        root = index.nodes[index.rootId]
        expectedMu = np.zeros(8, dtype=np.float32)
        expectedMu[0] = 1.0
        self.assertTrue(
            np.allclose(root.muC, expectedMu, rtol=0.0, atol=1e-7)
        )

        muC = root.muC.astype(np.float64)
        scoreA = float(
            np.dot(index.leaves["leaf-a"].vector.astype(np.float64), muC)
        )
        scoreB = float(
            np.dot(index.leaves["leaf-b"].vector.astype(np.float64), muC)
        )
        self.assertEqual(scoreA, scoreB)
        self.assertEqual(root.anchorLeafPtr, "leaf-a")
        self.assertEqual(
            index.resolveAnchorLeaf(index.rootId).leafId, "leaf-a"
        )


class TestV202MidLandPointerProvenance(
    MidLandPointerHelpers, unittest.TestCase
):
    """Verify pointer resolution and the minimal root summary surface."""

    def test_resolve_anchor_leaf_matches_source_provenance(self):
        for n in (3, 4):
            for dim in (8, EXPECTED_DIM):
                with self.subTest(n=n, dim=dim):
                    _, _, records, index = self.buildIndex(n, dim)
                    recordsByLeaf = {
                        record.leafId: record for record in records
                    }

                    for nodeId, node in index.nodes.items():
                        resolved = index.resolveAnchorLeaf(nodeId)
                        expected = recordsByLeaf[node.anchorLeafPtr]

                        self.assertIs(
                            resolved, index.leaves[node.anchorLeafPtr]
                        )
                        self.assertEqual(resolved.leafId, node.anchorLeafPtr)
                        self.assertEqual(
                            resolved.sourceId, expected.sourceId
                        )
                        self.assertEqual(
                            resolved.sourceSha256, expected.sourceSha256
                        )
                        self.assertTrue(
                            np.array_equal(resolved.vector, expected.vector)
                        )

                    with self.assertRaises(ValueError):
                        index.resolveAnchorLeaf("missing-node")

    def test_root_summary_exposes_only_routing_fields(self):
        _, _, _, index = self.buildIndex(4, 8)
        summary = index.rootSummary()

        self.assertEqual(
            set(summary),
            {"rootId", "muC", "anchorLeafPtr", "mass", "childIds"},
        )
        root = index.nodes[index.rootId]
        self.assertEqual(summary["rootId"], index.rootId)
        self.assertIs(summary["muC"], root.muC)
        self.assertEqual(summary["anchorLeafPtr"], root.anchorLeafPtr)
        self.assertEqual(summary["mass"], root.mass)
        self.assertEqual(summary["childIds"], root.children)


class TestV202MidLandPointerImmutability(
    MidLandPointerHelpers, unittest.TestCase
):
    """Verify zero re-blending, read-only storage, and bye accounting."""

    def test_leaf_vectors_are_readonly_bitwise_copies(self):
        for n in (3, 4):
            with self.subTest(n=n):
                manifest, vectors, records, index = self.buildIndex(n, 8)

                for record in records:
                    stored = index.leaves[record.leafId].vector
                    self.assertIsNot(stored, record.vector)
                    self.assertFalse(np.shares_memory(stored, record.vector))

                for leafId in manifest.leafOrder:
                    stored = index.leaves[leafId].vector
                    self.assertFalse(stored.flags.writeable)
                    self.assertEqual(
                        stored.tobytes(), vectors[leafId].tobytes()
                    )
                    self.assertFalse(
                        np.shares_memory(stored, vectors[leafId])
                    )

    def test_mutating_input_after_index_construction_has_no_effect(self):
        manifest, vectors, _, index = self.buildIndex(3, 8)
        originals = {
            leafId: vector.copy() for leafId, vector in vectors.items()
        }

        for vector in vectors.values():
            vector[...] = 0.0

        for leafId in manifest.leafOrder:
            stored = index.leaves[leafId].vector
            self.assertTrue(np.array_equal(stored, originals[leafId]))
            self.assertFalse(stored.flags.writeable)

    def test_mutating_input_after_record_construction_has_no_effect(self):
        manifest = buildStrict2BodyBt(self.leafIds(3))
        vectors = self.randomUnitVectors(manifest.leafOrder, 8, seed=7)
        originals = {
            leafId: vector.copy() for leafId, vector in vectors.items()
        }
        records = self.makeRecords(manifest, vectors)

        for vector in vectors.values():
            vector[...] = 0.0

        index = buildMidLandDotIndex(manifest, records, expectedDim=8)
        for leafId in manifest.leafOrder:
            self.assertTrue(
                np.array_equal(
                    index.leaves[leafId].vector, originals[leafId]
                )
            )

    def test_muC_is_not_aliased_or_equal_to_internal_leaf_vectors(self):
        for n in (3, 4):
            with self.subTest(n=n):
                _, _, _, index = self.buildIndex(n, 8)
                leafRecords = list(index.leaves.values())

                for node in index.nodes.values():
                    for leaf in leafRecords:
                        self.assertIsNot(node.muC, leaf.vector)
                        self.assertFalse(
                            np.shares_memory(node.muC, leaf.vector)
                        )
                    if node.children:
                        for leaf in leafRecords:
                            self.assertFalse(
                                np.array_equal(node.muC, leaf.vector)
                            )

    def test_bye_node_adds_zero_doc_count_and_mass(self):
        manifest, _, _, index = self.buildIndex(3, 8)
        byeIds = [
            nodeId
            for nodeId, node in manifest.nodes.items()
            if node.bye
        ]
        self.assertTrue(byeIds)

        root = index.nodes[index.rootId]
        self.assertEqual(root.docCountN, len(manifest.leafOrder))
        self.assertEqual(root.mass, math.log1p(len(manifest.leafOrder)))
        self.assertEqual(
            sum(
                index.nodes[childId].docCountN
                for childId in root.children
            ),
            root.docCountN,
        )

        for nodeId in byeIds:
            byeNode = index.nodes[nodeId]
            self.assertEqual(byeNode.docCountN, len(byeNode.leafIds))
            self.assertEqual(byeNode.mass, math.log1p(byeNode.docCountN))

        for node in index.nodes.values():
            self.assertEqual(node.docCountN, len(node.leafIds))
            self.assertEqual(node.mass, math.log1p(node.docCountN))


class TestV202MidLandPointerRejection(
    MidLandPointerHelpers, unittest.TestCase
):
    """Verify malformed vectors, records, and tampered indexes are rejected."""

    def setUp(self):
        self.manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        self.vectors = self.randomUnitVectors(
            self.manifest.leafOrder, 8, seed=11
        )

    def makeRecord(
        self, leafId="leaf-00", vector=None, sourceSha256=None
    ):
        if vector is None:
            vector = self.vectors[leafId]
        if sourceSha256 is None:
            sourceSha256 = self.sourceShaFor(leafId)
        return LeafVectorRecord(
            leafId=leafId,
            sourceId=self.sourceIdFor(leafId),
            sourceSha256=sourceSha256,
            vector=vector,
        )

    def buildValidIndex(self):
        _, _, _, index = self.buildIndex(4, 8, seed=37)
        return index

    @staticmethod
    def tamperIndex(index, nodeId, **changes):
        tamperedNode = copy.copy(index.nodes[nodeId])
        for field, value in changes.items():
            object.__setattr__(tamperedNode, field, value)
        nodes = dict(index.nodes)
        nodes[nodeId] = tamperedNode
        return replace(index, nodes=nodes)

    def test_zero_vector_rejected(self):
        with self.assertRaises(ValueError):
            self.makeRecord(vector=np.zeros(8, dtype=np.float32))

    def test_nan_and_inf_vectors_rejected(self):
        badVectors = (
            ("nan", np.full(8, np.nan, dtype=np.float32)),
            ("posInf", np.full(8, np.inf, dtype=np.float32)),
            ("negInf", np.full(8, -np.inf, dtype=np.float32)),
        )
        for label, vector in badVectors:
            with self.subTest(vector=label):
                with self.assertRaises(ValueError):
                    self.makeRecord(vector=vector)

    def test_float64_vector_rejected(self):
        vector = np.zeros(8, dtype=np.float64)
        vector[0] = 1.0
        with self.assertRaises(ValueError):
            self.makeRecord(vector=vector)

    def test_wrong_dim_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        vectors = self.randomUnitVectors(manifest.leafOrder, 4, seed=13)
        records = self.makeRecords(manifest, vectors)

        with self.assertRaises(ValueError):
            buildMidLandDotIndex(manifest, records, expectedDim=8)

    def test_non_unit_norm_rejected(self):
        for scale in (0.5, 1.5):
            with self.subTest(scale=scale):
                vector = np.zeros(8, dtype=np.float32)
                vector[0] = scale
                with self.assertRaises(ValueError):
                    self.makeRecord(vector=vector)

    def test_invalid_source_sha256_rejected(self):
        badDigests = (
            "",
            "0" * 63,
            "0" * 65,
            "g" * 64,
            "not-a-sha256",
            " " + "0" * 63,
        )
        for digest in badDigests:
            with self.subTest(digest=digest):
                with self.assertRaises(ValueError):
                    self.makeRecord(sourceSha256=digest)

    def test_missing_and_extra_leaf_records_rejected(self):
        manifest = buildStrict2BodyBt(self.leafIds(3))
        vectors = self.randomUnitVectors(manifest.leafOrder, 8, seed=17)
        records = self.makeRecords(manifest, vectors)

        with self.assertRaises(ValueError):
            buildMidLandDotIndex(
                manifest, records[:-1], expectedDim=8
            )

        extraVector = self.randomUnitVectors(
            ["leaf-03"], 8, seed=19
        )["leaf-03"]
        extraRecord = LeafVectorRecord(
            leafId="leaf-03",
            sourceId=self.sourceIdFor("leaf-03"),
            sourceSha256=self.sourceShaFor("leaf-03"),
            vector=extraVector,
        )
        with self.assertRaises(ValueError):
            buildMidLandDotIndex(
                manifest, records + [extraRecord], expectedDim=8
            )

    def test_same_count_wrong_leaf_identity_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        vectors = self.randomUnitVectors(manifest.leafOrder, 8, seed=23)
        records = self.makeRecords(manifest, vectors)
        impostorVector = self.randomUnitVectors(
            ["leaf-99"], 8, seed=29
        )["leaf-99"]
        impostor = LeafVectorRecord(
            leafId="leaf-99",
            sourceId=self.sourceIdFor("leaf-99"),
            sourceSha256=self.sourceShaFor("leaf-99"),
            vector=impostorVector,
        )

        with self.assertRaises(ValueError):
            buildMidLandDotIndex(
                manifest, [records[0], impostor], expectedDim=8
            )

    def test_duplicate_leaf_id_rejected(self):
        manifest = buildStrict2BodyBt(["leaf-00", "leaf-01"])
        vectors = self.randomUnitVectors(manifest.leafOrder, 8, seed=31)
        records = self.makeRecords(manifest, vectors)
        duplicate = self.makeRecord(
            leafId="leaf-00",
            vector=vectors["leaf-00"],
            sourceSha256=self.sourceShaFor("leaf-00"),
        )

        with self.assertRaises(ValueError):
            buildMidLandDotIndex(
                manifest, [records[0], duplicate], expectedDim=8
            )

    def test_tampered_mass_rejected(self):
        index = self.buildValidIndex()
        root = index.nodes[index.rootId]
        tampered = self.tamperIndex(
            index, index.rootId, mass=root.mass + 1.0
        )

        with self.assertRaises(ValueError):
            validateMidLandDotIndex(tampered)

    def test_tampered_doc_count_rejected(self):
        index = self.buildValidIndex()
        root = index.nodes[index.rootId]
        tampered = self.tamperIndex(
            index, index.rootId, docCountN=root.docCountN + 1
        )

        with self.assertRaises(ValueError):
            validateMidLandDotIndex(tampered)

    def test_tampered_mu_c_rejected(self):
        index = self.buildValidIndex()
        root = index.nodes[index.rootId]
        tamperedMu = np.array(
            -root.muC, dtype=np.float32, order="C", copy=True
        )
        tamperedMu.setflags(write=False)
        tampered = self.tamperIndex(
            index, index.rootId, muC=tamperedMu
        )

        with self.assertRaises(ValueError):
            validateMidLandDotIndex(tampered)

    def test_valid_index_passes_validator(self):
        self.assertIsNone(validateMidLandDotIndex(self.buildValidIndex()))


if __name__ == "__main__":
    unittest.main()
