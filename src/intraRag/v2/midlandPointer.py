"""Pure semantic pointer roots over strict binary tournament manifests.

V2-02 (MidLand Dot): aggregate read-only leaf vectors bottom-up into routing
centroids while keeping every anchor pointer aimed at an actual leaf record.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .topology import StrictBtManifest, validateStrictBtManifest


EXPECTED_DIM = 4096
DEFAULT_EPS = 1e-12
_NORM_TOLERANCE = 1e-4
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


def _isCanonicalId(value: object) -> bool:
    """Return whether value is a non-empty, already-stripped string."""

    return isinstance(value, str) and bool(value) and value == value.strip()


def _l2Norm(vector: np.ndarray) -> float:
    """Compute an L2 norm without float32 accumulation surprises."""

    return float(np.linalg.norm(vector.astype(np.float64, copy=False)))


def _readonlyFloat32(vector: np.ndarray, name: str) -> np.ndarray:
    """Validate a vector and return an immutable contiguous float32 copy."""

    if not isinstance(vector, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray")
    if vector.dtype != np.float32:
        raise ValueError(f"{name} must have dtype float32")
    if vector.ndim != 1:
        raise ValueError(f"{name} must be 1D")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")

    copied = np.array(vector, dtype=np.float32, order="C", copy=True)
    copied.setflags(write=False)
    return copied


def _unitVector(vector: np.ndarray, name: str) -> np.ndarray:
    """Validate a unit-length vector and return an immutable copy."""

    copied = _readonlyFloat32(vector, name)
    norm = _l2Norm(copied)
    if not math.isfinite(norm) or abs(norm - 1.0) > _NORM_TOLERANCE:
        raise ValueError(f"{name} must have L2 unit norm")
    return copied


@dataclass(frozen=True)
class LeafVectorRecord:
    """Immutable provenance and semantic vector for one leaf."""

    leafId: str
    sourceId: str
    sourceSha256: str
    vector: np.ndarray

    def __post_init__(self) -> None:
        if not _isCanonicalId(self.leafId):
            raise ValueError("leafId must be a non-empty stripped string")
        if not _isCanonicalId(self.sourceId):
            raise ValueError("sourceId must be a non-empty stripped string")
        if not isinstance(self.sourceSha256, str) or not _SHA256_PATTERN.fullmatch(
            self.sourceSha256
        ):
            raise ValueError("sourceSha256 must be a 64-character hex digest")
        object.__setattr__(self, "vector", _unitVector(self.vector, "vector"))


@dataclass(frozen=True)
class MidLandDotNode:
    """Routing data for one manifest node; never a synthetic leaf."""

    nodeId: str
    children: tuple[str, ...]
    leafIds: tuple[str, ...]
    bye: bool
    docCountN: int
    mass: float
    muC: np.ndarray
    anchorLeafPtr: str

    def __post_init__(self) -> None:
        if not _isCanonicalId(self.nodeId):
            raise ValueError("nodeId must be a non-empty stripped string")
        if not isinstance(self.children, tuple) or any(
            not _isCanonicalId(childId) for childId in self.children
        ):
            raise ValueError("children must be a tuple of canonical node IDs")
        if (
            not isinstance(self.leafIds, tuple)
            or not self.leafIds
            or any(not _isCanonicalId(leafId) for leafId in self.leafIds)
        ):
            raise ValueError("leafIds must be a non-empty tuple of canonical leaf IDs")
        if len(set(self.leafIds)) != len(self.leafIds):
            raise ValueError("leafIds must be disjoint")
        if not isinstance(self.bye, bool):
            raise ValueError("bye must be a bool")
        if isinstance(self.docCountN, bool) or not isinstance(self.docCountN, int):
            raise ValueError("docCountN must be an int")
        if self.docCountN < 1 or self.docCountN != len(self.leafIds):
            raise ValueError("docCountN must equal the disjoint leaf count")
        if isinstance(self.mass, bool) or not isinstance(self.mass, (int, float)):
            raise ValueError("mass must be a number")
        if not math.isfinite(float(self.mass)) or not math.isclose(
            float(self.mass), math.log1p(self.docCountN), rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("mass must equal log1p(docCountN)")
        if not _isCanonicalId(self.anchorLeafPtr):
            raise ValueError("anchorLeafPtr must be a non-empty stripped string")
        if self.anchorLeafPtr not in self.leafIds:
            raise ValueError("anchorLeafPtr must identify a descendant leaf")
        object.__setattr__(self, "muC", _unitVector(self.muC, "muC"))


@dataclass(frozen=True)
class MidLandDotIndex:
    """Validated pointer root over a strict tournament manifest."""

    manifest: StrictBtManifest
    nodes: dict[str, MidLandDotNode]
    leaves: dict[str, LeafVectorRecord]
    rootId: str
    dim: int

    def resolveAnchorLeaf(self, nodeId: str) -> LeafVectorRecord:
        """Return the real leaf record referenced by nodeId's anchor pointer."""

        if nodeId not in self.nodes:
            raise ValueError(f"unknown nodeId: {nodeId}")
        anchorId = self.nodes[nodeId].anchorLeafPtr
        if anchorId not in self.leaves:
            raise ValueError(f"anchorLeafPtr does not resolve to a leaf: {anchorId}")
        if self.leaves[anchorId].leafId != anchorId:
            raise ValueError("anchor leaf key and leafId differ")
        return self.leaves[anchorId]

    def rootSummary(self) -> dict[str, Any]:
        """Expose only the routing-relevant fields of the root pointer."""

        root = self.nodes[self.rootId]
        return {
            "rootId": self.rootId,
            "muC": root.muC,
            "anchorLeafPtr": root.anchorLeafPtr,
            "mass": root.mass,
            "childIds": root.children,
        }


def _normalizeSum(sumVector: np.ndarray, eps: float) -> np.ndarray:
    """Normalize a vector sum into a read-only unit float32 centroid."""

    norm = max(_l2Norm(sumVector), eps)
    muC = np.array(sumVector / norm, dtype=np.float32, order="C", copy=True)
    if not np.all(np.isfinite(muC)):
        raise ValueError("routing centroid contains non-finite values")
    if abs(_l2Norm(muC) - 1.0) > _NORM_TOLERANCE:
        raise ValueError("routing centroid must have L2 unit norm")
    muC.setflags(write=False)
    return muC


def _bestAnchor(
    leafIds: Sequence[str],
    leaves: dict[str, LeafVectorRecord],
    muC: np.ndarray,
) -> str:
    """Pick max cosine similarity, breaking exact ties by lowest leafId."""

    bestLeafId: str | None = None
    bestScore = -math.inf
    muC64 = muC.astype(np.float64)
    muCNorm = _l2Norm(muC)
    for leafId in sorted(leafIds):
        leaf64 = leaves[leafId].vector.astype(np.float64)
        denominator = _l2Norm(leaf64) * muCNorm
        if denominator <= 0.0:
            raise ValueError("cannot compute cosine for a zero vector")
        score = float(np.dot(leaf64, muC64) / denominator)
        if score > bestScore:
            bestLeafId = leafId
            bestScore = score
    if bestLeafId is None:
        raise ValueError("cannot select an anchor without leaves")
    return bestLeafId


def buildMidLandDotIndex(
    manifest: StrictBtManifest,
    leafRecords: Sequence[LeafVectorRecord],
    expectedDim: int = EXPECTED_DIM,
    eps: float = DEFAULT_EPS,
) -> MidLandDotIndex:
    """Build an immutable MidLand Dot pointer index over a strict manifest."""

    validateStrictBtManifest(manifest)
    if isinstance(expectedDim, bool) or not isinstance(expectedDim, int):
        raise ValueError("expectedDim must be an int")
    if expectedDim < 1:
        raise ValueError("expectedDim must be at least 1")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError("eps must be a positive finite number")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("eps must be a positive finite number")
    if isinstance(leafRecords, (str, bytes)):
        raise ValueError("leafRecords must be a sequence of LeafVectorRecord")
    try:
        records = list(leafRecords)
    except TypeError as exc:
        raise ValueError(
            "leafRecords must be a sequence of LeafVectorRecord"
        ) from exc
    if len(records) != len(manifest.leafOrder):
        raise ValueError("leafRecords must match manifest.leafOrder 1-to-1")

    leaves: dict[str, LeafVectorRecord] = {}
    for record in records:
        if not isinstance(record, LeafVectorRecord):
            raise ValueError("leafRecords entries must be LeafVectorRecord instances")
        if record.leafId in leaves:
            raise ValueError(f"duplicate leaf record: {record.leafId}")
        if not _isCanonicalId(record.sourceId):
            raise ValueError("sourceId must be a non-empty stripped string")
        if not isinstance(record.sourceSha256, str) or not _SHA256_PATTERN.fullmatch(
            record.sourceSha256
        ):
            raise ValueError("sourceSha256 must be a 64-character hex digest")
        if not isinstance(record.vector, np.ndarray):
            raise ValueError("leaf vectors must be numpy arrays")
        if record.vector.dtype != np.float32 or record.vector.ndim != 1:
            raise ValueError("leaf vectors must be 1D float32 arrays")
        if record.vector.shape != (expectedDim,):
            raise ValueError("leaf vector dimension does not match expectedDim")
        if not np.all(np.isfinite(record.vector)):
            raise ValueError("leaf vectors must be finite")
        if not (0.999 < _l2Norm(record.vector) < 1.001):
            raise ValueError("leaf vectors must have L2 norm within (0.999, 1.001)")
        leaves[record.leafId] = LeafVectorRecord(
            leafId=record.leafId,
            sourceId=record.sourceId,
            sourceSha256=record.sourceSha256,
            vector=record.vector,
        )

    if set(leaves) != set(manifest.leafOrder):
        raise ValueError("leafRecords must match manifest.leafOrder 1-to-1")

    nodes: dict[str, MidLandDotNode] = {}
    sums: dict[str, np.ndarray] = {}

    def buildNode(nodeId: str) -> np.ndarray:
        if nodeId in sums:
            return sums[nodeId]
        manifestNode = manifest.nodes[nodeId]
        if not manifestNode.children:
            if manifestNode.leafIds != (nodeId,):
                raise ValueError("manifest leafIds mismatch")
            sumVector = leaves[nodeId].vector.astype(np.float64)
        else:
            if len(manifestNode.children) != 2:
                raise ValueError(f"internal node {nodeId} must have two children")
            childSums = [buildNode(childId) for childId in manifestNode.children]
            sumVector = np.sum(
                np.stack(childSums, axis=0), axis=0, dtype=np.float64
            )

        muC = _normalizeSum(sumVector, float(eps))
        if manifestNode.children:
            docCountN = sum(
                nodes[childId].docCountN for childId in manifestNode.children
            )
        else:
            docCountN = 1
        if docCountN != len(manifestNode.leafIds):
            raise ValueError(f"docCountN does not match disjoint leafIds on {nodeId}")

        nodes[nodeId] = MidLandDotNode(
            nodeId=nodeId,
            children=manifestNode.children,
            leafIds=manifestNode.leafIds,
            bye=manifestNode.bye,
            docCountN=docCountN,
            mass=math.log1p(docCountN),
            muC=muC,
            anchorLeafPtr=_bestAnchor(manifestNode.leafIds, leaves, muC),
        )
        sums[nodeId] = sumVector
        return sumVector

    buildNode(manifest.rootId)
    if set(nodes) != set(manifest.nodes):
        raise ValueError("not every manifest node was indexed")

    return MidLandDotIndex(
        manifest=manifest,
        nodes=nodes,
        leaves=leaves,
        rootId=manifest.rootId,
        dim=expectedDim,
    )


def validateMidLandDotIndex(index: MidLandDotIndex) -> None:
    """Raise ValueError unless pointer, provenance, dtype, and mass invariants hold."""

    if not isinstance(index, MidLandDotIndex):
        raise ValueError("index must be a MidLandDotIndex")
    validateStrictBtManifest(index.manifest)
    if isinstance(index.dim, bool) or not isinstance(index.dim, int) or index.dim < 1:
        raise ValueError("dim must be a positive int")
    if not isinstance(index.nodes, dict) or not isinstance(index.leaves, dict):
        raise ValueError("nodes and leaves must be dictionaries")
    if index.rootId != index.manifest.rootId or index.rootId not in index.nodes:
        raise ValueError("rootId must match the manifest root")
    if set(index.leaves) != set(index.manifest.leafOrder):
        raise ValueError("leaves must match manifest.leafOrder 1-to-1")
    if set(index.nodes) != set(index.manifest.nodes):
        raise ValueError("nodes must match manifest nodes 1-to-1")

    for leafId, record in index.leaves.items():
        if not isinstance(record, LeafVectorRecord) or record.leafId != leafId:
            raise ValueError("invalid leaf record entry")
        if not isinstance(record.vector, np.ndarray):
            raise ValueError("leaf vectors must be numpy arrays")
        if record.vector.dtype != np.float32 or record.vector.ndim != 1:
            raise ValueError("leaf vectors must be 1D float32 arrays")
        if record.vector.shape != (index.dim,):
            raise ValueError("leaf vector dimension mismatch")
        if not np.all(np.isfinite(record.vector)):
            raise ValueError("leaf vectors must be finite")
        if record.vector.flags.writeable:
            raise ValueError("leaf vectors must be read-only")
        if not (0.999 < _l2Norm(record.vector) < 1.001):
            raise ValueError("leaf vectors must be unit norm")
        if not _isCanonicalId(record.sourceId):
            raise ValueError("sourceId must be a non-empty stripped string")
        if not isinstance(record.sourceSha256, str) or not _SHA256_PATTERN.fullmatch(
            record.sourceSha256
        ):
            raise ValueError("sourceSha256 must be a 64-character hex digest")

    visited: set[str] = set()

    def validateNode(nodeId: str) -> tuple[int, np.ndarray]:
        if nodeId in visited:
            raise ValueError("node has multiple parents")
        visited.add(nodeId)
        manifestNode = index.manifest.nodes[nodeId]
        if nodeId not in index.nodes:
            raise ValueError(f"missing node: {nodeId}")
        node = index.nodes[nodeId]
        if not isinstance(node, MidLandDotNode) or node.nodeId != nodeId:
            raise ValueError("invalid node entry")
        if node.children != manifestNode.children or node.leafIds != manifestNode.leafIds:
            raise ValueError(f"node topology mismatch on {nodeId}")
        if node.bye != manifestNode.bye:
            raise ValueError(f"bye mismatch on {nodeId}")
        if not isinstance(node.muC, np.ndarray):
            raise ValueError(f"muC must be a numpy array on {nodeId}")
        if node.muC.dtype != np.float32 or node.muC.ndim != 1:
            raise ValueError(f"muC must be a 1D float32 array on {nodeId}")
        if node.muC.shape != (index.dim,):
            raise ValueError(f"muC dimension mismatch on {nodeId}")
        if not np.all(np.isfinite(node.muC)):
            raise ValueError(f"muC must be finite on {nodeId}")
        if node.muC.flags.writeable:
            raise ValueError(f"muC must be read-only on {nodeId}")
        if abs(_l2Norm(node.muC) - 1.0) > _NORM_TOLERANCE:
            raise ValueError(f"muC must be unit norm on {nodeId}")
        if node.docCountN != len(node.leafIds) or node.docCountN < 1:
            raise ValueError(f"invalid docCountN on {nodeId}")
        if not math.isclose(
            node.mass, math.log1p(node.docCountN), rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"invalid mass on {nodeId}")
        if node.anchorLeafPtr not in node.leafIds:
            raise ValueError(f"anchorLeafPtr is not a descendant leaf on {nodeId}")
        if node.anchorLeafPtr not in index.leaves:
            raise ValueError(f"anchorLeafPtr does not resolve on {nodeId}")
        if index.leaves[node.anchorLeafPtr].vector is node.muC:
            raise ValueError("muC must never be stored as a leaf vector")

        if not manifestNode.children:
            if node.leafIds != (nodeId,):
                raise ValueError(f"invalid leaf node {nodeId}")
            expectedCount = 1
            sumVector = index.leaves[nodeId].vector.astype(np.float64)
        else:
            if len(manifestNode.children) != 2:
                raise ValueError(f"internal node {nodeId} must have two children")
            childResults = [
                validateNode(childId) for childId in manifestNode.children
            ]
            expectedCount = sum(result[0] for result in childResults)
            childLeafSets = [
                set(index.nodes[childId].leafIds)
                for childId in manifestNode.children
            ]
            if childLeafSets[0] & childLeafSets[1]:
                raise ValueError(f"leafIds are not disjoint on {nodeId}")
            sumVector = np.sum(
                np.stack([result[1] for result in childResults], axis=0),
                axis=0,
                dtype=np.float64,
            )

        expectedMu = _normalizeSum(sumVector, DEFAULT_EPS)
        if not np.allclose(node.muC, expectedMu, rtol=0.0, atol=1e-7):
            raise ValueError(f"muC does not match child vector sum on {nodeId}")
        if node.docCountN != expectedCount:
            raise ValueError(f"docCountN is not disjoint on {nodeId}")
        if node.anchorLeafPtr != _bestAnchor(node.leafIds, index.leaves, node.muC):
            raise ValueError(f"anchorLeafPtr is not deterministic on {nodeId}")
        return node.docCountN, sumVector

    validateNode(index.rootId)
    if visited != set(index.manifest.nodes):
        raise ValueError("not every manifest node is reachable")
    rootAnchorId = index.nodes[index.rootId].anchorLeafPtr
    if rootAnchorId not in index.leaves:
        raise ValueError("root anchor does not resolve to an actual leaf")
    if index.leaves[rootAnchorId].leafId != rootAnchorId:
        raise ValueError("root anchor leafId mismatch")
