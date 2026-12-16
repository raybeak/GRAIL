"""Read-only two-body cross-branch bridge index over frozen MidLand roots.

V2-03 connects a frozen :class:`~intraRag.v2.midlandPointer.MidLandDotIndex`
to a pinned target branch snapshot with a sparse, deterministic top-K edge
set.  Building or burning a bridge never rebuilds the frozen source branch.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .midlandPointer import MidLandDotIndex, validateMidLandDotIndex


BRIDGE_SCHEMA_VERSION = "v2.0"
READ_ONLY_BRIDGE_ERROR = "BridgeIndex and frozen source are read-only"

_NORM_TOLERANCE = 1e-4
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


def _isCanonicalId(value: object) -> bool:
    """Return whether value is a non-empty, already-stripped string."""

    return isinstance(value, str) and bool(value) and value == value.strip()


def _isSha256(value: object) -> bool:
    """Return whether value is a 64-character hexadecimal SHA-256 digest."""

    return isinstance(value, str) and _SHA256_PATTERN.fullmatch(value) is not None


def _sha256Hex(payload: str) -> str:
    """Return the lowercase SHA-256 digest of a canonical UTF-8 payload."""

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonicalJson(payload: Any) -> str:
    """Serialize a payload using the repository's canonical JSON form."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _float32BytesHex(vector: np.ndarray) -> str:
    """Return an exact, platform-stable hexadecimal encoding of float32 data."""

    contiguous = np.ascontiguousarray(vector, dtype=np.float32)
    return contiguous.tobytes(order="C").hex()


def _vectorL2Norm(vector: np.ndarray) -> float:
    """Compute an L2 norm without float32 accumulation surprises."""

    return float(np.linalg.norm(vector.astype(np.float64, copy=False)))


def _validateUnitFloat32Matrix(
    vectors: object, itemCount: int, name: str
) -> np.ndarray:
    """Validate and return an immutable finite unit float32 ``(N, D)`` copy."""

    if not isinstance(vectors, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray")
    if vectors.dtype != np.float32:
        raise ValueError(f"{name} must have dtype float32")
    if vectors.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    if vectors.shape[0] != itemCount:
        raise ValueError(f"{name} row count must match itemIds")
    if vectors.shape[1] < 1:
        raise ValueError(f"{name} must have at least one dimension")
    if not np.all(np.isfinite(vectors)):
        raise ValueError(f"{name} must contain only finite values")

    copied = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if copied.shape[0]:
        norms = np.linalg.norm(copied.astype(np.float64, copy=False), axis=1)
        if not np.all(np.isfinite(norms)):
            raise ValueError(f"{name} must have finite norms")
        if np.any(np.abs(norms - 1.0) > _NORM_TOLERANCE):
            raise ValueError(f"{name} rows must have L2 unit norm")
    copied.setflags(write=False)
    return copied


class _ReadOnlyDict(dict[str, tuple["BridgeEdge", ...]]):
    """A dict-compatible mapping whose mutation helpers are hard read-only."""

    def __init__(self, initial: Mapping[str, tuple["BridgeEdge", ...]]) -> None:
        dict.__init__(self, initial)

    @staticmethod
    def _raiseReadOnly() -> None:
        raise RuntimeError(READ_ONLY_BRIDGE_ERROR)

    def __setitem__(
        self, key: str, value: tuple["BridgeEdge", ...]
    ) -> None:
        self._raiseReadOnly()

    def __delitem__(self, key: str) -> None:
        self._raiseReadOnly()

    def __ior__(self, other: Any) -> _ReadOnlyDict:
        self._raiseReadOnly()

    def clear(self) -> None:
        self._raiseReadOnly()

    def pop(self, key: str, default: Any = None) -> Any:
        self._raiseReadOnly()

    def popitem(self) -> Any:
        self._raiseReadOnly()

    def setdefault(self, key: str, default: Any = None) -> Any:
        self._raiseReadOnly()

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._raiseReadOnly()


@dataclass(frozen=True)
class BridgeEdge:
    """One directed, immutable, two-endpoint bridge edge."""

    srcId: str
    dstId: str
    score: float
    pairKey: str

    def __post_init__(self) -> None:
        if not _isCanonicalId(self.srcId) or not _isCanonicalId(self.dstId):
            raise ValueError("srcId and dstId must be canonical IDs")
        if self.srcId == self.dstId:
            raise ValueError("a bridge edge must have two distinct endpoints")
        if "|" in self.srcId or "|" in self.dstId:
            raise ValueError("bridge endpoint IDs must not contain '|'")
        if self.pairKey != f"{self.srcId}|{self.dstId}":
            raise ValueError("pairKey must be the canonical srcId|dstId pair")
        if isinstance(self.score, bool) or not isinstance(
            self.score, (int, float, np.floating)
        ):
            raise ValueError("score must be a finite float in [-1, 1]")
        score = float(self.score)
        if not math.isfinite(score) or not -1.0 <= score <= 1.0:
            raise ValueError("score must be a finite float in [-1, 1]")
        object.__setattr__(self, "score", score)


@dataclass(frozen=True)
class BranchSnapshotRef:
    """Immutable pinned target-branch snapshot used as a bridge base."""

    branchId: str
    snapshotSha256: str
    itemIds: tuple[str, ...]
    vectors: np.ndarray
    buildCount: int = 0

    def __post_init__(self) -> None:
        if not _isCanonicalId(self.branchId):
            raise ValueError("branchId must be a non-empty stripped string")
        if not _isSha256(self.snapshotSha256):
            raise ValueError("snapshotSha256 must be a 64-character hex digest")
        if not isinstance(self.itemIds, tuple) or any(
            not _isCanonicalId(itemId) for itemId in self.itemIds
        ):
            raise ValueError("itemIds must be a tuple of canonical IDs")
        if len(set(self.itemIds)) != len(self.itemIds):
            raise ValueError("itemIds must be unique")
        if (
            isinstance(self.buildCount, bool)
            or not isinstance(self.buildCount, int)
            or self.buildCount < 0
        ):
            raise ValueError("buildCount must be a non-negative int")
        object.__setattr__(
            self,
            "vectors",
            _validateUnitFloat32Matrix(
                self.vectors, len(self.itemIds), "vectors"
            ),
        )


@dataclass(frozen=True)
class ReadOnlyBridgeIndex:
    """Immutable sparse bridge from a frozen source to a pinned target base."""

    schemaVersion: str
    topK: int
    sourceSnapshotSha256: str
    targetBaseSha256: str
    edges: tuple[BridgeEdge, ...]
    bySource: dict[str, tuple[BridgeEdge, ...]]
    contentSha256: str

    def __post_init__(self) -> None:
        if self.schemaVersion != BRIDGE_SCHEMA_VERSION:
            raise ValueError("unsupported bridge schemaVersion")
        if (
            isinstance(self.topK, bool)
            or not isinstance(self.topK, int)
            or self.topK < 1
        ):
            raise ValueError("topK must be an int >= 1")
        if not _isSha256(self.sourceSnapshotSha256):
            raise ValueError(
                "sourceSnapshotSha256 must be a 64-character hex digest"
            )
        if not _isSha256(self.targetBaseSha256):
            raise ValueError("targetBaseSha256 must be a 64-character hex digest")
        if not isinstance(self.edges, tuple) or any(
            not isinstance(edge, BridgeEdge) for edge in self.edges
        ):
            raise ValueError("edges must be a tuple of BridgeEdge instances")
        if not isinstance(self.bySource, Mapping):
            raise ValueError("bySource must be a mapping")

        normalized: dict[str, tuple[BridgeEdge, ...]] = {}
        for sourceId, neighbors in self.bySource.items():
            if not _isCanonicalId(sourceId):
                raise ValueError("bySource keys must be canonical source IDs")
            if not isinstance(neighbors, tuple) or any(
                not isinstance(edge, BridgeEdge) for edge in neighbors
            ):
                raise ValueError("bySource values must be BridgeEdge tuples")
            normalized[sourceId] = neighbors
        object.__setattr__(self, "bySource", _ReadOnlyDict(normalized))

        if not _isSha256(self.contentSha256):
            raise ValueError("contentSha256 must be a 64-character hex digest")

    def mutate(self, *args: Any, **kwargs: Any) -> None:
        """Reject every in-place mutation attempt."""

        raise RuntimeError(READ_ONLY_BRIDGE_ERROR)

    def mutatingHelper(self, *args: Any, **kwargs: Any) -> None:
        """Reject the named mutating-helper entry point."""

        raise RuntimeError(READ_ONLY_BRIDGE_ERROR)

    def rebuild(self, *args: Any, **kwargs: Any) -> None:
        """Reject any attempt to rebuild the frozen bridge or its source."""

        raise RuntimeError(READ_ONLY_BRIDGE_ERROR)

    def rebuildFromSource(self, *args: Any, **kwargs: Any) -> None:
        """Reject source-triggered bridge rebuilds."""

        raise RuntimeError(READ_ONLY_BRIDGE_ERROR)

    def appendEdge(self, *args: Any, **kwargs: Any) -> None:
        """Reject edge insertion."""

        raise RuntimeError(READ_ONLY_BRIDGE_ERROR)

    def removeEdge(self, *args: Any, **kwargs: Any) -> None:
        """Reject edge removal."""

        raise RuntimeError(READ_ONLY_BRIDGE_ERROR)


def _snapshotPayload(index: MidLandDotIndex) -> dict[str, Any]:
    """Build the canonical manifest-plus-leaves payload for a source digest."""

    leaves: list[dict[str, str]] = []
    for leafId in sorted(index.leaves):
        record = index.leaves[leafId]
        leaves.append(
            {
                "leafId": leafId,
                "sourceId": record.sourceId,
                "sourceSha256": record.sourceSha256,
                "vector": _float32BytesHex(record.vector),
            }
        )
    return {
        "manifestContentSha256": index.manifest.contentSha256,
        "leaves": leaves,
    }


def computeSnapshotSha256(index: MidLandDotIndex) -> str:
    """Compute a canonical digest over manifest content and leaf SHA/vectors.

    The digest binds the manifest's ``contentSha256`` and every leaf's stable
    identity, provenance SHA-256, and exact float32 vector bytes.  Leaf order is
    canonicalized by ``leafId`` so dictionary insertion order cannot affect it.
    """

    if not isinstance(index, MidLandDotIndex):
        raise ValueError("index must be a MidLandDotIndex")
    if not isinstance(index.manifest.contentSha256, str):
        raise ValueError("manifest contentSha256 must be a string")
    if not isinstance(index.leaves, Mapping):
        raise ValueError("leaves must be a mapping")
    for leafId, record in index.leaves.items():
        if not _isCanonicalId(leafId):
            raise ValueError("leaf IDs must be canonical")
        if record.leafId != leafId:
            raise ValueError("leaf key and leafId differ")
    return _sha256Hex(_canonicalJson(_snapshotPayload(index)))


def _edgePayload(edge: BridgeEdge) -> dict[str, Any]:
    """Return the canonical serializable form of one bridge edge."""

    return {
        "srcId": edge.srcId,
        "dstId": edge.dstId,
        "score": float(edge.score),
        "pairKey": edge.pairKey,
    }


def _bridgeContentSha256(
    schemaVersion: str,
    topK: int,
    sourceSnapshotSha256: str,
    targetBaseSha256: str,
    edges: tuple[BridgeEdge, ...],
    bySource: Mapping[str, tuple[BridgeEdge, ...]],
) -> str:
    """Compute the canonical bridge content digest."""

    payload = {
        "schemaVersion": schemaVersion,
        "topK": topK,
        "sourceSnapshotSha256": sourceSnapshotSha256,
        "targetBaseSha256": targetBaseSha256,
        "edges": [_edgePayload(edge) for edge in edges],
        "bySource": [
            {
                "srcId": sourceId,
                "edges": [
                    _edgePayload(edge) for edge in bySource[sourceId]
                ],
            }
            for sourceId in sorted(bySource)
        ],
    }
    return _sha256Hex(_canonicalJson(payload))


def _validateTargetSnapshot(targetBranch: BranchSnapshotRef) -> None:
    """Re-validate a target ref, including read-only finite unit vectors."""

    if not isinstance(targetBranch, BranchSnapshotRef):
        raise ValueError("targetBranch must be a BranchSnapshotRef")
    if not _isCanonicalId(targetBranch.branchId):
        raise ValueError("branchId must be a non-empty stripped string")
    if not _isSha256(targetBranch.snapshotSha256):
        raise ValueError("snapshotSha256 must be a 64-character hex digest")
    if not isinstance(targetBranch.itemIds, tuple) or any(
        not _isCanonicalId(itemId) for itemId in targetBranch.itemIds
    ):
        raise ValueError("itemIds must be a tuple of canonical IDs")
    if len(set(targetBranch.itemIds)) != len(targetBranch.itemIds):
        raise ValueError("itemIds must be unique")
    if targetBranch.vectors.flags.writeable:
        raise ValueError("target vectors must be read-only")
    _validateUnitFloat32Matrix(
        targetBranch.vectors, len(targetBranch.itemIds), "vectors"
    )


def _sourceVectors(
    frozenSource: MidLandDotIndex,
) -> list[tuple[str, np.ndarray]]:
    """Return routing centroids for internal nodes and vectors for leaves."""

    vectors: dict[str, np.ndarray] = {
        nodeId: node.muC for nodeId, node in frozenSource.nodes.items()
    }
    for leafId, record in frozenSource.leaves.items():
        vectors[leafId] = record.vector
    return [(sourceId, vectors[sourceId]) for sourceId in sorted(vectors)]


def buildReadOnlyBridgeIndex(
    frozenSource: MidLandDotIndex,
    targetBranch: BranchSnapshotRef,
    topK: int = 3,
    expectedSourceSha256: str | None = None,
    expectedTargetSha256: str | None = None,
    builderHook: Callable[[], None] | None = None,
) -> ReadOnlyBridgeIndex:
    """Build a sparse deterministic top-K bridge without rebuilding the source.

    ``builderHook`` is deliberately accepted only as a read-only tripwire.  It
    is never invoked; frozen source construction belongs to V2-02, not V2-03.
    """

    if isinstance(topK, bool) or not isinstance(topK, int) or topK < 1:
        raise ValueError("topK must be an int >= 1")
    if not isinstance(frozenSource, MidLandDotIndex):
        raise ValueError("frozenSource must be a MidLandDotIndex")
    validateMidLandDotIndex(frozenSource)
    _validateTargetSnapshot(targetBranch)

    sourceSnapshotSha256 = computeSnapshotSha256(frozenSource)
    if (
        expectedSourceSha256 is not None
        and sourceSnapshotSha256 != expectedSourceSha256
    ):
        raise ValueError("stale frozen source snapshot SHA-256 mismatch")
    if (
        expectedTargetSha256 is not None
        and targetBranch.snapshotSha256 != expectedTargetSha256
    ):
        raise ValueError("stale target base snapshot SHA-256 mismatch")
    if frozenSource.dim != targetBranch.vectors.shape[1]:
        raise ValueError("source and target vector dimensions differ")

    targetIds = targetBranch.itemIds
    targetVectors = targetBranch.vectors
    edges: list[BridgeEdge] = []
    bySource: dict[str, tuple[BridgeEdge, ...]] = {}

    for sourceId, sourceVector in _sourceVectors(frozenSource):
        if targetIds:
            # One source row at a time: no persistent dense N x M matrix is
            # created or stored in the returned artifact.
            scores = np.dot(targetVectors, sourceVector)
            scores = np.clip(scores, np.float32(-1.0), np.float32(1.0))
            ranked = sorted(
                (
                    index
                    for index, targetId in enumerate(targetIds)
                    if targetId != sourceId
                ),
                key=lambda index: (-float(scores[index]), targetIds[index]),
            )
            selected = ranked[:topK]
        else:
            selected = []

        sourceEdges = tuple(
            BridgeEdge(
                srcId=sourceId,
                dstId=targetIds[index],
                score=float(scores[index]),
                pairKey=f"{sourceId}|{targetIds[index]}",
            )
            for index in selected
        )
        bySource[sourceId] = sourceEdges
        edges.extend(sourceEdges)

    orderedEdges = tuple(
        sorted(
            edges,
            key=lambda edge: (edge.srcId, -edge.score, edge.dstId),
        )
    )
    contentSha256 = _bridgeContentSha256(
        BRIDGE_SCHEMA_VERSION,
        topK,
        sourceSnapshotSha256,
        targetBranch.snapshotSha256,
        orderedEdges,
        bySource,
    )
    return ReadOnlyBridgeIndex(
        schemaVersion=BRIDGE_SCHEMA_VERSION,
        topK=topK,
        sourceSnapshotSha256=sourceSnapshotSha256,
        targetBaseSha256=targetBranch.snapshotSha256,
        edges=orderedEdges,
        bySource=bySource,
        contentSha256=contentSha256,
    )


def _expectedBySource(
    edges: tuple[BridgeEdge, ...]
) -> dict[str, tuple[BridgeEdge, ...]]:
    """Group edges by source while preserving their canonical order."""

    grouped: dict[str, list[BridgeEdge]] = {}
    for edge in edges:
        grouped.setdefault(edge.srcId, []).append(edge)
    return {sourceId: tuple(grouped[sourceId]) for sourceId in sorted(grouped)}


def validateBridgeIndex(
    bridge: ReadOnlyBridgeIndex,
    frozenSourceSha256: str,
    targetBaseSha256: str,
) -> None:
    """Raise ``ValueError`` unless schema, hashes, and sparse edges are valid."""

    if not isinstance(bridge, ReadOnlyBridgeIndex):
        raise ValueError("bridge must be a ReadOnlyBridgeIndex")
    if bridge.schemaVersion != BRIDGE_SCHEMA_VERSION:
        raise ValueError("unsupported bridge schemaVersion")
    if (
        isinstance(bridge.topK, bool)
        or not isinstance(bridge.topK, int)
        or bridge.topK < 1
    ):
        raise ValueError("topK must be an int >= 1")
    if not _isSha256(frozenSourceSha256) or not _isSha256(targetBaseSha256):
        raise ValueError("frozen source and target hashes must be SHA-256 digests")
    if bridge.sourceSnapshotSha256 != frozenSourceSha256:
        raise ValueError("frozen source snapshot SHA-256 mismatch")
    if bridge.targetBaseSha256 != targetBaseSha256:
        raise ValueError("target base snapshot SHA-256 mismatch")
    if not isinstance(bridge.edges, tuple) or any(
        not isinstance(edge, BridgeEdge) for edge in bridge.edges
    ):
        raise ValueError("edges must be a tuple of BridgeEdge instances")
    if not isinstance(bridge.bySource, Mapping):
        raise ValueError("bySource must be a mapping")

    expectedOrder = tuple(
        sorted(
            bridge.edges,
            key=lambda edge: (edge.srcId, -edge.score, edge.dstId),
        )
    )
    if bridge.edges != expectedOrder:
        raise ValueError("edges are not in canonical (srcId, score, dstId) order")

    seenPairs: set[tuple[str, str]] = set()
    seenPairKeys: set[str] = set()
    for edge in bridge.edges:
        if edge.srcId == edge.dstId:
            raise ValueError("self bridge edges are forbidden")
        if edge.pairKey != f"{edge.srcId}|{edge.dstId}":
            raise ValueError("pairKey is not canonical")
        pair = (edge.srcId, edge.dstId)
        if pair in seenPairs or edge.pairKey in seenPairKeys:
            raise ValueError("duplicate bridge edge endpoints")
        seenPairs.add(pair)
        seenPairKeys.add(edge.pairKey)
        if not math.isfinite(edge.score) or not -1.0 <= edge.score <= 1.0:
            raise ValueError("edge score is outside [-1, 1]")

    grouped = _expectedBySource(bridge.edges)
    for sourceId, neighbors in bridge.bySource.items():
        if not _isCanonicalId(sourceId):
            raise ValueError("bySource keys must be canonical source IDs")
        if not isinstance(neighbors, tuple) or any(
            not isinstance(edge, BridgeEdge) for edge in neighbors
        ):
            raise ValueError("bySource values must be BridgeEdge tuples")
        if len(neighbors) > bridge.topK:
            raise ValueError("bySource exceeds the strict per-source topK bound")
        if any(edge.srcId != sourceId for edge in neighbors):
            raise ValueError("bySource key and edge srcId differ")
        if neighbors:
            if grouped.get(sourceId) != neighbors:
                raise ValueError("bySource does not match canonical edge order")
        elif sourceId in grouped:
            raise ValueError("bySource is missing source edges")
    if set(grouped) - set(bridge.bySource):
        raise ValueError("bySource is missing an edge source")

    for sourceId, neighbors in grouped.items():
        if len(neighbors) > bridge.topK:
            raise ValueError("edges exceed the strict per-source topK bound")
        for previous, current in zip(neighbors, neighbors[1:]):
            if current.score > previous.score:
                raise ValueError("bridge scores are not descending")
            if (
                current.score == previous.score
                and current.dstId < previous.dstId
            ):
                raise ValueError("equal-score bridge edges are not dstId ascending")
        if bridge.bySource.get(sourceId) != neighbors:
            raise ValueError("bySource and edges differ")

    expectedContentSha256 = _bridgeContentSha256(
        bridge.schemaVersion,
        bridge.topK,
        bridge.sourceSnapshotSha256,
        bridge.targetBaseSha256,
        bridge.edges,
        bridge.bySource,
    )
    if bridge.contentSha256 != expectedContentSha256:
        raise ValueError("bridge contentSha256 mismatch")


def lookupBridgeNeighbors(
    bridge: ReadOnlyBridgeIndex, srcId: str
) -> tuple[BridgeEdge, ...]:
    """Return an immutable source-neighbor tuple, or ``()`` when unknown."""

    if not isinstance(bridge, ReadOnlyBridgeIndex):
        raise ValueError("bridge must be a ReadOnlyBridgeIndex")
    if not _isCanonicalId(srcId):
        return ()
    return tuple(bridge.bySource.get(srcId, ()))


def simulateTargetBurnWithDelta(
    frozenSource: MidLandDotIndex,
    bridge: ReadOnlyBridgeIndex,
    preBurnSourceSha256: str,
    newTargetDelta: BranchSnapshotRef,
    sourceBuilderTripwire: Callable[[], None],
) -> tuple[BranchSnapshotRef, dict[str, Any]]:
    """Simulate a target-only burn while proving the frozen source is untouched.

    The source builder tripwire is never invoked.  The returned delta ref is a
    fresh target snapshot object whose ``buildCount`` records the simulated
    target rebuild; neither ``frozenSource`` nor ``bridge`` is mutated.
    """

    if not isinstance(frozenSource, MidLandDotIndex):
        raise ValueError("frozenSource must be a MidLandDotIndex")
    if not isinstance(bridge, ReadOnlyBridgeIndex):
        raise ValueError("bridge must be a ReadOnlyBridgeIndex")
    if not isinstance(newTargetDelta, BranchSnapshotRef):
        raise ValueError("newTargetDelta must be a BranchSnapshotRef")
    _validateTargetSnapshot(newTargetDelta)

    validateMidLandDotIndex(frozenSource)
    preSourceSha256 = computeSnapshotSha256(frozenSource)
    if preSourceSha256 != preBurnSourceSha256:
        raise ValueError("stale frozen source snapshot SHA-256 mismatch")
    if preSourceSha256 != bridge.sourceSnapshotSha256:
        raise ValueError("bridge does not pin the frozen source snapshot")
    validateBridgeIndex(bridge, preSourceSha256, bridge.targetBaseSha256)

    preBridgeContentSha256 = bridge.contentSha256
    preBridgeEdges = bridge.edges

    # Isolated target burn: construct a fresh delta ref and never call the
    # source builder tripwire.
    burnedDelta = BranchSnapshotRef(
        branchId=newTargetDelta.branchId,
        snapshotSha256=newTargetDelta.snapshotSha256,
        itemIds=newTargetDelta.itemIds,
        vectors=newTargetDelta.vectors,
        buildCount=newTargetDelta.buildCount + 1,
    )

    validateMidLandDotIndex(frozenSource)
    postSourceSha256 = computeSnapshotSha256(frozenSource)
    sourceUnchanged = (
        postSourceSha256 == preSourceSha256 == preBurnSourceSha256
        and postSourceSha256 == bridge.sourceSnapshotSha256
    )
    bridgeUnchanged = (
        bridge.contentSha256 == preBridgeContentSha256
        and bridge.edges == preBridgeEdges
        and bridge.edges is preBridgeEdges
    )
    if not sourceUnchanged:
        raise RuntimeError("frozen source changed during target burn")
    if not bridgeUnchanged:
        raise RuntimeError("bridge changed during target burn")

    summary: dict[str, Any] = {
        "schemaVersion": bridge.schemaVersion,
        "topK": bridge.topK,
        "preBurnSourceSha256": preSourceSha256,
        "postBurnSourceSha256": postSourceSha256,
        "sourceSha256Before": preSourceSha256,
        "sourceSha256After": postSourceSha256,
        "sourceSnapshotSha256": bridge.sourceSnapshotSha256,
        "frozenSourceSha256": postSourceSha256,
        "sourceSha256Unchanged": sourceUnchanged,
        "frozenSourceSha256Unchanged": sourceUnchanged,
        "sourceIntact": sourceUnchanged,
        "sourceRebuildCount": 0,
        "frozenSourceRebuildCount": 0,
        "sourceBuilderCallCount": 0,
        "sourceBuilderTripwireInvoked": False,
        "preBurnBridgeContentSha256": preBridgeContentSha256,
        "postBurnBridgeContentSha256": bridge.contentSha256,
        "bridgeContentSha256": bridge.contentSha256,
        "bridgeContentSha256Unchanged": bridgeUnchanged,
        "bridgeIntact": bridgeUnchanged,
        "targetBaseSha256": bridge.targetBaseSha256,
        "targetDeltaBranchId": burnedDelta.branchId,
        "targetDeltaSnapshotSha256": burnedDelta.snapshotSha256,
        "newTargetSnapshotSha256": burnedDelta.snapshotSha256,
        "targetBuildCountBefore": newTargetDelta.buildCount,
        "targetBuildCount": burnedDelta.buildCount,
        "targetBuildCountAfter": burnedDelta.buildCount,
        "edgeCount": len(bridge.edges),
        "isolated": True,
    }
    return burnedDelta, summary


__all__ = [
    "BRIDGE_SCHEMA_VERSION",
    "READ_ONLY_BRIDGE_ERROR",
    "BranchSnapshotRef",
    "BridgeEdge",
    "ReadOnlyBridgeIndex",
    "buildReadOnlyBridgeIndex",
    "computeSnapshotSha256",
    "lookupBridgeNeighbors",
    "simulateTargetBurnWithDelta",
    "validateBridgeIndex",
]