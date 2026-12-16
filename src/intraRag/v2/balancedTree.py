"""Balanced four-leaf expansion for GRAIL V2 R'_4/R'_2 burns."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np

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
from .oddBtPilot import OddBtPilotSnapshot, OddBtPilotStore, ingestComplianceLeaf


@dataclass(frozen=True)
class BalancedExpansionSnapshot:
    generation: int
    activeIndex: MidLandDotIndex
    m13Index: MidLandDotIndex
    m24Index: MidLandDotIndex
    r2Record: LeafVectorRecord
    r4Record: LeafVectorRecord
    m13ContentSha256: str
    m24ContentSha256: str
    m13BuildCount: int
    m24BuildCount: int
    rootId: str
    m13RootId: str
    m24RootId: str
    activeLeafIds: tuple[str, ...]


@dataclass(frozen=True)
class BalancedBurnReport:
    generationBefore: int
    generationAfter: int
    m13Rebuilds: int
    m24Rebuilds: int
    m13HashBefore: str
    m13HashAfter: str
    m24HashBefore: str
    m24HashAfter: str
    balancedShapeValid: bool
    danglingPointers: int


def branchScopedCacheKey(branchRootId: str, branchSha256: str, querySha256: str) -> str:
    """Return a cache key isolated to one branch root, content hash, and query."""
    for name, value in (
        ("branchRootId", branchRootId),
        ("branchSha256", branchSha256),
        ("querySha256", querySha256),
    ):
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError(f"{name} must be a non-empty canonical string")
        if any(ch in value for ch in ("\n", "\r", "\x00")):
            raise ValueError(f"{name} contains non-canonical characters")
    return f"{branchRootId}:{branchSha256}:{querySha256}"


def _composeBalancedRootIndex(
    m13Index: MidLandDotIndex,
    m13RawSum: np.ndarray,
    m24Index: MidLandDotIndex,
    m24RawSum: np.ndarray,
    eps: float = DEFAULT_EPS,
) -> MidLandDotIndex:
    """Compose two frozen 2-leaf indexes under a strict balanced 4-leaf root."""
    if m13Index.dim != m24Index.dim:
        raise ValueError("M13/M24 dimensions differ")
    if len(m13Index.manifest.leafOrder) != 2 or len(m24Index.manifest.leafOrder) != 2:
        raise ValueError("Balanced root requires two leaves per branch")
    m13_leaves = set(m13Index.manifest.leafOrder)
    m24_leaves = set(m24Index.manifest.leafOrder)
    if m13_leaves & m24_leaves:
        raise ValueError("M13/M24 leafIds must be disjoint")
    if set(m13Index.manifest.nodes) & set(m24Index.manifest.nodes):
        raise ValueError("M13/M24 nodeIds must be disjoint")
    if m13RawSum.shape != (m13Index.dim,) or m24RawSum.shape != (m24Index.dim,):
        raise ValueError("Raw branch sum dimension mismatch")

    children = tuple(sorted((m13Index.rootId, m24Index.rootId)))
    pair_key = f"{children[0]}|{children[1]}"
    root_id = _internalNodeId(pair_key)
    leaf_order = tuple(sorted((*m13Index.manifest.leafOrder, *m24Index.manifest.leafOrder)))
    if len(leaf_order) != 4 or set(leaf_order) != m13_leaves | m24_leaves:
        raise ValueError("Balanced root must cover four distinct leaves exactly once")

    manifest_nodes = {**m13Index.manifest.nodes, **m24Index.manifest.nodes}
    manifest_nodes[m13Index.rootId] = replace(manifest_nodes[m13Index.rootId], parentId=root_id)
    manifest_nodes[m24Index.rootId] = replace(manifest_nodes[m24Index.rootId], parentId=root_id)
    manifest_nodes[root_id] = StrictBtNode(root_id, None, children, leaf_order, False, pair_key)
    manifest = StrictBtManifest(
        schemaVersion=SCHEMA_VERSION,
        rootId=root_id,
        nodes=manifest_nodes,
        leafOrder=leaf_order,
        contentSha256=_sha256Hex(
            _canonicalPayload(SCHEMA_VERSION, root_id, manifest_nodes, leaf_order)
        ),
    )
    validateStrictBtManifest(manifest)

    active_nodes = {**m13Index.nodes, **m24Index.nodes}
    active_leaves = {**m13Index.leaves, **m24Index.leaves}
    root_sum = np.asarray(m13RawSum, dtype=np.float64) + np.asarray(m24RawSum, dtype=np.float64)
    root_mu = _normalizeSum(root_sum, eps)
    root_anchor = _bestAnchor(leaf_order, active_leaves, root_mu)
    active_nodes[root_id] = MidLandDotNode(
        root_id, children, leaf_order, False, 4, math.log1p(4), root_mu, root_anchor
    )
    active = MidLandDotIndex(manifest, active_nodes, active_leaves, root_id, m13Index.dim)
    validateMidLandDotIndex(active)

    root = active.nodes[root_id]
    if len(root.children) != 2 or set(root.children) != {m13Index.rootId, m24Index.rootId}:
        raise ValueError("Balanced root does not connect exactly the M13/M24 roots")
    if any(not active.nodes[child].children for child in root.children):
        raise ValueError("Balanced root cannot have a leaf directly attached")
    if set(active.manifest.leafOrder) != m13_leaves | m24_leaves:
        raise ValueError("Balanced branches do not partition all leaves")
    return active


def _raw_sum(index: MidLandDotIndex, eps: float) -> np.ndarray:
    vectors = [index.leaves[leaf_id].vector.astype(np.float64) for leaf_id in index.manifest.leafOrder]
    return np.sum(np.stack(vectors, axis=0), axis=0, dtype=np.float64)


class BalancedExpansionStore:
    """Frozen-M13 balanced tree with atomic, branch-scoped R4/R2 replacement."""

    def __init__(
        self,
        m13Source: OddBtPilotStore | OddBtPilotSnapshot | MidLandDotIndex,
        r2Record: LeafVectorRecord,
        r4SalesRecord: LeafVectorRecord,
        expectedDim: int = 4096,
        eps: float = DEFAULT_EPS,
    ) -> None:
        if isinstance(m13Source, MidLandDotIndex):
            m13_index, m13_count = m13Source, 1
        else:
            source = m13Source.snapshot() if isinstance(m13Source, OddBtPilotStore) else m13Source
            m13_index = source.m13Index
            m13_count = source.m13BuildCount
        validateMidLandDotIndex(m13_index)
        r2 = ingestComplianceLeaf(r2Record, expectedDim)
        r4 = ingestComplianceLeaf(r4SalesRecord, expectedDim)
        m13_ids = set(m13_index.manifest.leafOrder)
        if len(m13_ids) != 2 or len(m13_ids | {r2.leafId, r4.leafId}) != 4:
            raise ValueError("All four balanced leafIds must be distinct")
        if m13_index.dim != expectedDim:
            raise ValueError("M13 dimension does not match expectedDim")

        self._expectedDim = expectedDim
        self._eps = eps
        self._lock = threading.RLock()
        self._m13Index = m13_index
        self._m13BuildCount = m13_count
        self._m13RawSum = _raw_sum(m13_index, eps)
        self._m13ContentSha256 = m13_index.manifest.contentSha256
        self._m24BuildCount = 0
        self._cache: dict[str, Any] = {}
        m24_index, m24_raw = self._build_m24(r2, r4)
        self._m24BuildCount = 1
        active = _composeBalancedRootIndex(m13_index, self._m13RawSum, m24_index, m24_raw, eps)
        self._snapshot = BalancedExpansionSnapshot(
            1, active, m13_index, m24_index, r2, r4,
            self._m13ContentSha256, m24_index.manifest.contentSha256,
            m13_count, 1, active.rootId, m13_index.rootId, m24_index.rootId,
            active.manifest.leafOrder,
        )

    @property
    def generation(self) -> int:
        with self._lock:
            return self._snapshot.generation

    @property
    def m13BuildCount(self) -> int:
        return self._m13BuildCount

    @property
    def m24BuildCount(self) -> int:
        with self._lock:
            return self._snapshot.m24BuildCount

    @property
    def m13ContentSha256(self) -> str:
        return self._m13ContentSha256

    @property
    def m24ContentSha256(self) -> str:
        with self._lock:
            return self._snapshot.m24ContentSha256

    def snapshot(self) -> BalancedExpansionSnapshot:
        with self._lock:
            return self._snapshot

    def readConsistent(self, readerFn: Callable[[BalancedExpansionSnapshot], Any]) -> Any:
        with self._lock:
            return readerFn(self._snapshot)

    def getCachedQuery(self, branchId: str, querySha256: str) -> Any | None:
        branch_sha = self._branch_sha(branchId)
        key = branchScopedCacheKey(branchId, branch_sha, querySha256)
        with self._lock:
            return self._cache.get(key)

    def putCachedQuery(self, branchId: str, querySha256: str, value: Any) -> str:
        branch_sha = self._branch_sha(branchId)
        key = branchScopedCacheKey(branchId, branch_sha, querySha256)
        with self._lock:
            self._cache[key] = value
        return key

    def burnAndSwapR4(
        self, newR4Record: LeafVectorRecord, simulatePublishFailure: bool = False
    ) -> BalancedBurnReport:
        return self._burn("r4", newR4Record, simulatePublishFailure)

    def burnAndSwapR2(
        self, newR2Record: LeafVectorRecord, simulatePublishFailure: bool = False
    ) -> BalancedBurnReport:
        return self._burn("r2", newR2Record, simulatePublishFailure)

    def _build_m24(
        self, r2: LeafVectorRecord, r4: LeafVectorRecord
    ) -> tuple[MidLandDotIndex, np.ndarray]:
        manifest = buildStrict2BodyBt((r2.leafId, r4.leafId))
        index = buildMidLandDotIndex(
            manifest, (r2, r4), expectedDim=self._expectedDim, eps=self._eps
        )
        return index, _raw_sum(index, self._eps)

    def _branch_sha(self, branch_id: str) -> str:
        snap = self.snapshot()
        if branch_id == snap.m13RootId:
            return snap.m13ContentSha256
        if branch_id == snap.m24RootId:
            return snap.m24ContentSha256
        if branch_id == snap.rootId:
            return snap.activeIndex.manifest.contentSha256
        raise ValueError("Unknown branch rootId")

    def _burn(
        self, kind: str, record: LeafVectorRecord, simulate_failure: bool
    ) -> BalancedBurnReport:
        with self._lock:
            before = self._snapshot
        staged_record = ingestComplianceLeaf(record, self._expectedDim)
        if kind == "r4":
            r2, r4 = before.r2Record, staged_record
        else:
            r2, r4 = staged_record, before.r4Record
        if len(set(before.m13Index.manifest.leafOrder) | {r2.leafId, r4.leafId}) != 4:
            raise ValueError("Staged leafIds must be distinct from M13 and each other")

        m24_index, m24_raw = self._build_m24(r2, r4)
        active = _composeBalancedRootIndex(
            before.m13Index, self._m13RawSum, m24_index, m24_raw, self._eps
        )
        staged = BalancedExpansionSnapshot(
            before.generation + 1, active, before.m13Index, m24_index, r2, r4,
            before.m13ContentSha256, m24_index.manifest.contentSha256,
            before.m13BuildCount, before.m24BuildCount + 1,
            active.rootId, before.m13Index.rootId, m24_index.rootId,
            active.manifest.leafOrder,
        )
        if simulate_failure:
            raise RuntimeError("Simulated publish failure; live snapshot preserved")
        with self._lock:
            if self._snapshot is not before:
                raise RuntimeError("Concurrent burn detected; staged publish aborted")
            self._snapshot = staged
        return BalancedBurnReport(
            before.generation, staged.generation, 0, 1,
            before.m13ContentSha256, staged.m13ContentSha256,
            before.m24ContentSha256, staged.m24ContentSha256,
            True, 0,
        )