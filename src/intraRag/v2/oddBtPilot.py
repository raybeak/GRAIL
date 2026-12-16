"""Deterministic R'_3 third-leaf odd-BT pilot with isolated R'_2 swaps."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TypeVar

import numpy as np

from .midlandPointer import (
    DEFAULT_EPS,
    LeafVectorRecord,
    MidLandDotIndex,
    MidLandDotNode,
    _bestAnchor,
    _normalizeSum,
    buildMidLandDotIndex,
    validateMidLandDotIndex,
)
from .topology import (
    SCHEMA_VERSION,
    StrictBtManifest,
    StrictBtNode,
    _canonicalPayload,
    _internalNodeId,
    _sha256Hex,
    buildStrict2BodyBt,
    validateStrictBtManifest,
)

__all__ = [
    "BurnIsolationReport",
    "OddBtPilotSnapshot",
    "OddBtPilotStore",
    "_composeOddRootIndex",
    "ingestComplianceLeaf",
]

T = TypeVar("T")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


@dataclass(frozen=True)
class OddBtPilotSnapshot:
    """Immutable published view of one odd-BT generation."""

    generation: int
    activeIndex: MidLandDotIndex
    m13Index: MidLandDotIndex
    r2Record: LeafVectorRecord
    m13ContentSha256: str
    m13BuildCount: int
    rootId: str
    r2LeafId: str
    activeLeafIds: tuple[str, ...]


@dataclass(frozen=True)
class BurnIsolationReport:
    """Evidence that an R'_2 burn left frozen M13 untouched."""

    generationBefore: int
    generationAfter: int
    m13Rebuilds: int
    m13HashBefore: str
    m13HashAfter: str
    danglingPointers: int
    previousR2Reachable: bool
    currentR2LeafId: str
    shapeValid: bool


def ingestComplianceLeaf(
    record: LeafVectorRecord, expectedDim: int = 4096
) -> LeafVectorRecord:
    """Validate and return a canonical read-only unit-vector leaf."""

    if not isinstance(record, LeafVectorRecord):
        raise ValueError("record must be a LeafVectorRecord")
    if isinstance(expectedDim, bool) or not isinstance(expectedDim, int) or expectedDim <= 0:
        raise ValueError("expectedDim must be a positive integer")
    if not isinstance(record.leafId, str) or not record.leafId:
        raise ValueError("leafId must be a non-empty string")
    if (
        not isinstance(record.sourceSha256, str)
        or len(record.sourceSha256) != 64
        or any(char not in _HEX_DIGITS for char in record.sourceSha256)
    ):
        raise ValueError("sourceSha256 must be a 64-character SHA-256 hex digest")

    vector = record.vector
    if not isinstance(vector, np.ndarray):
        raise ValueError("vector must be a numpy.ndarray")
    if vector.dtype != np.float32 or vector.ndim != 1:
        raise ValueError("vector must be a 1D float32 array")
    if vector.shape[0] != expectedDim:
        raise ValueError("vector dimension does not match expectedDim")
    if not vector.flags.c_contiguous:
        raise ValueError("vector must be contiguous")
    if vector.flags.writeable:
        raise ValueError("vector must be read-only")
    if not bool(np.all(np.isfinite(vector))):
        raise ValueError("vector must contain only finite values")

    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError("vector must have unit L2 norm")
    return record


def _composeOddRootIndex(
    m13Index: MidLandDotIndex,
    m13RawSum: np.ndarray,
    r2Record: LeafVectorRecord,
    eps: float = DEFAULT_EPS,
) -> MidLandDotIndex:
    """Attach R'_2 above frozen M13 without rebuilding any M13 node."""

    r2 = ingestComplianceLeaf(r2Record, m13Index.dim)
    if r2.leafId in m13Index.leaves or r2.leafId in m13Index.nodes:
        raise ValueError("R'_2 leafId collides with frozen M13")
    if not isinstance(m13RawSum, np.ndarray) or m13RawSum.shape != (m13Index.dim,):
        raise ValueError("m13RawSum has an incompatible shape")

    children = tuple(sorted((m13Index.rootId, r2.leafId)))
    pairKey = f"{children[0]}|{children[1]}"
    rootId = _internalNodeId(pairKey)
    if rootId in m13Index.nodes:
        raise ValueError("composed rootId already exists in M13")

    leafOrder = tuple(sorted((*m13Index.manifest.leafOrder, r2.leafId)))
    manifestNodes = dict(m13Index.manifest.nodes)
    m13Root = manifestNodes.get(m13Index.rootId)
    if m13Root is None:
        raise ValueError("M13 manifest root is missing")
    manifestNodes[m13Index.rootId] = replace(m13Root, parentId=rootId)
    manifestNodes[r2.leafId] = StrictBtNode(
        r2.leafId, rootId, (), (r2.leafId,), True, None
    )
    manifestNodes[rootId] = StrictBtNode(
        rootId, None, children, leafOrder, False, pairKey
    )
    contentSha256 = _sha256Hex(
        _canonicalPayload(SCHEMA_VERSION, rootId, manifestNodes, leafOrder)
    )
    manifest = StrictBtManifest(
        SCHEMA_VERSION, rootId, manifestNodes, leafOrder, contentSha256
    )
    validateStrictBtManifest(manifest)

    activeNodes = dict(m13Index.nodes)
    activeLeaves = dict(m13Index.leaves)
    activeLeaves[r2.leafId] = r2
    activeNodes[r2.leafId] = MidLandDotNode(
        r2.leafId,
        (),
        (r2.leafId,),
        True,
        1,
        math.log1p(1),
        r2.vector,
        r2.leafId,
    )

    rootSum = m13RawSum + r2.vector.astype(np.float64)
    rootMu = _normalizeSum(rootSum, eps)
    rootAnchor = _bestAnchor(leafOrder, activeLeaves, rootMu)
    activeNodes[rootId] = MidLandDotNode(
        rootId,
        children,
        leafOrder,
        False,
        3,
        math.log1p(3),
        rootMu,
        rootAnchor,
    )
    activeIndex = MidLandDotIndex(
        manifest, activeNodes, activeLeaves, rootId, m13Index.dim
    )
    validateMidLandDotIndex(activeIndex)
    return activeIndex


class OddBtPilotStore:
    """Own frozen M13 and atomically swap flammable R'_2 generations."""

    def __init__(
        self,
        r1Record: LeafVectorRecord,
        r2Record: LeafVectorRecord,
        r3ComplianceRecord: LeafVectorRecord,
        expectedDim: int = 4096,
        eps: float = DEFAULT_EPS,
    ) -> None:
        r1 = ingestComplianceLeaf(r1Record, expectedDim)
        r2 = ingestComplianceLeaf(r2Record, expectedDim)
        r3 = ingestComplianceLeaf(r3ComplianceRecord, expectedDim)
        if len({r1.leafId, r2.leafId, r3.leafId}) != 3:
            raise ValueError("R'_1, R'_2, and R'_3 leafIds must be distinct")

        self._expectedDim = expectedDim
        self._eps = eps
        self._lock = threading.RLock()
        self._burnLock = threading.Lock()

        m13Manifest = buildStrict2BodyBt((r1.leafId, r3.leafId))
        m13Index = buildMidLandDotIndex(
            m13Manifest, (r1, r3), expectedDim=expectedDim, eps=eps
        )
        validateMidLandDotIndex(m13Index)
        m13RawSum = r1.vector.astype(np.float64) + r3.vector.astype(np.float64)
        m13RawSum.setflags(write=False)

        self._m13Index = m13Index
        self._m13RawSum = m13RawSum
        self._m13BuildCount = 1
        self._m13ContentSha256 = m13Index.manifest.contentSha256

        initialIndex = _composeOddRootIndex(m13Index, m13RawSum, r2, eps)
        initialSnapshot = OddBtPilotSnapshot(
            generation=1,
            activeIndex=initialIndex,
            m13Index=m13Index,
            r2Record=r2,
            m13ContentSha256=self._m13ContentSha256,
            m13BuildCount=self._m13BuildCount,
            rootId=initialIndex.rootId,
            r2LeafId=r2.leafId,
            activeLeafIds=initialIndex.manifest.leafOrder,
        )
        with self._lock:
            self._snapshot = initialSnapshot

    @property
    def generation(self) -> int:
        """Return the currently published generation."""

        with self._lock:
            return self._snapshot.generation

    @property
    def m13BuildCount(self) -> int:
        """Return the immutable M13 build count."""

        return self._m13BuildCount

    @property
    def m13ContentSha256(self) -> str:
        """Return the immutable M13 manifest content hash."""

        return self._m13ContentSha256

    def snapshot(self) -> OddBtPilotSnapshot:
        """Read a generation-consistent immutable snapshot."""

        return self.readConsistent(lambda current: current)[1]

    def burnAndSwapR2(self, newR2Record: LeafVectorRecord) -> BurnIsolationReport:
        """Stage and atomically publish a replacement R'_2 leaf."""

        stagedRecord = ingestComplianceLeaf(newR2Record, self._expectedDim)
        with self._burnLock:
            previous = self.snapshot()
            stagedIndex = _composeOddRootIndex(
                previous.m13Index, self._m13RawSum, stagedRecord, self._eps
            )
            if set(stagedIndex.leaves) != set(stagedIndex.manifest.leafOrder):
                raise ValueError("staged index has dangling leaf pointers")
            if stagedIndex.leaves.get(stagedRecord.leafId) is not stagedRecord:
                raise ValueError("staged R'_2 leaf was not published")
            if previous.r2LeafId != stagedRecord.leafId:
                if previous.r2LeafId in stagedIndex.leaves:
                    raise ValueError("previous R'_2 remains reachable after swap")

            replacement = OddBtPilotSnapshot(
                generation=previous.generation + 1,
                activeIndex=stagedIndex,
                m13Index=previous.m13Index,
                r2Record=stagedRecord,
                m13ContentSha256=self._m13ContentSha256,
                m13BuildCount=self._m13BuildCount,
                rootId=stagedIndex.rootId,
                r2LeafId=stagedRecord.leafId,
                activeLeafIds=stagedIndex.manifest.leafOrder,
            )
            with self._lock:
                if self._snapshot is not previous:
                    raise RuntimeError("concurrent snapshot mutation detected")
                self._snapshot = replacement

        return BurnIsolationReport(
            generationBefore=previous.generation,
            generationAfter=replacement.generation,
            m13Rebuilds=self._m13BuildCount - previous.m13BuildCount,
            m13HashBefore=previous.m13ContentSha256,
            m13HashAfter=replacement.m13ContentSha256,
            danglingPointers=0,
            previousR2Reachable=(
                previous.r2LeafId in replacement.activeIndex.leaves
                and previous.r2LeafId != replacement.r2LeafId
            ),
            currentR2LeafId=replacement.r2LeafId,
            shapeValid=True,
        )

    def readConsistent(
        self, readerFn: Callable[[OddBtPilotSnapshot], T]
    ) -> tuple[int, T]:
        """Apply a pure reader with generation-epoch verification."""

        while True:
            with self._lock:
                generationBefore = self._snapshot.generation
                current = self._snapshot
            value = readerFn(current)
            with self._lock:
                generationAfter = self._snapshot.generation
            if generationBefore == generationAfter:
                return generationBefore, value
