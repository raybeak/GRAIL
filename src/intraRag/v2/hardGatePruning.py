"""Fail-closed hard-gate obstacle pruning and append-only provenance for GRAIL V2-05."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from numbers import Integral
import math

import numpy as np

from .bridgeIndex import ReadOnlyBridgeIndex, lookupBridgeNeighbors
from .gravityAstar import (
    AstarSearchResult,
    AstarTraceStep,
    BranchGeometry,
    GravityAstarConfig,
    runGravityAstarSearch,
)
from .midlandPointer import MidLandDotIndex, MidLandDotNode

ALLOWED_GATE_STATUSES = ('ALLOW', 'BLOCK', 'UNKNOWN', 'ERROR')

__all__ = [
    'ALLOWED_GATE_STATUSES',
    'GateDecision',
    'ProvenanceHop',
    'ProvenanceChain',
    'HardGatePrunedResult',
    'evaluateHardGate',
    'appendProvenanceHop',
    'validateProvenanceChain',
    'runHardGatePrunedSearch',
]

_MISSING = object()


def _isCanonicalText(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value.strip() == value


def _requireCanonicalText(value: object, field: str) -> None:
    if not _isCanonicalText(value):
        raise ValueError(f'{field} must be a non-empty stripped string')


def _validateHopIndex(value: object) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError('hopIndex must be a non-negative integer, not bool')


def _validateQueryArray(
    queryVec: np.ndarray, *, dim: int | None = None, unit: bool = False
) -> None:
    if not isinstance(queryVec, np.ndarray):
        raise ValueError('queryVec must be a numpy array')
    if queryVec.dtype != np.dtype(np.float32) or queryVec.ndim != 1:
        raise ValueError('queryVec must be a 1D float32 array')
    if not bool(np.all(np.isfinite(queryVec))):
        raise ValueError('queryVec must contain only finite values')
    if dim is not None and queryVec.shape[0] != dim:
        raise ValueError('queryVec dimension does not match index.dim')
    if unit:
        norm = float(np.linalg.norm(queryVec))
        if not math.isfinite(norm) or not math.isclose(
            norm, 1.0, rel_tol=1e-5, abs_tol=1e-6
        ):
            raise ValueError('queryVec must be a unit vector')


@dataclass(frozen=True)
class GateDecision:
    nodeId: str
    allowed: bool
    status: str
    reason: str

    def __post_init__(self) -> None:
        _requireCanonicalText(self.nodeId, 'nodeId')
        if not isinstance(self.status, str) or self.status not in ALLOWED_GATE_STATUSES:
            raise ValueError('status must be one of ALLOWED_GATE_STATUSES')
        if not isinstance(self.allowed, bool) or self.allowed is not (
            self.status == 'ALLOW'
        ):
            raise ValueError('allowed must equal (status == ALLOW)')
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError('reason must be non-empty')


@dataclass(frozen=True)
class ProvenanceHop:
    hopIndex: int
    nodeId: str
    parentId: str | None
    gateStatus: str

    def __post_init__(self) -> None:
        _validateHopIndex(self.hopIndex)
        _requireCanonicalText(self.nodeId, 'nodeId')
        if self.parentId is not None:
            _requireCanonicalText(self.parentId, 'parentId')
        if self.gateStatus != 'ALLOW':
            raise ValueError('provenance hops accept only ALLOW gate status')


@dataclass(frozen=True)
class ProvenanceChain:
    hops: tuple[ProvenanceHop, ...]
    nodeIds: tuple[str, ...]
    isValid: bool
    stageAPassed: bool
    stageCPassed: bool
    blockedNodes: tuple[str, ...]


@dataclass(frozen=True)
class HardGatePrunedResult:
    searchResult: AstarSearchResult
    provenance: ProvenanceChain
    gateDecisions: tuple[GateDecision, ...]
    prunedNodeIds: tuple[str, ...]
    stageAFailClosed: bool
    stageCFailClosed: bool


def _makeDecision(nodeId: str, status: str, reason: str) -> GateDecision:
    return GateDecision(nodeId, status == 'ALLOW', status, reason)


def _isNaNScalar(value: object) -> bool:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _containsNan(value: object, seen: set[int] | None = None) -> bool:
    if _isNaNScalar(value):
        return True
    if seen is None:
        seen = set()
    if isinstance(value, Mapping):
        if id(value) in seen:
            return False
        seen.add(id(value))
        return any(
            _containsNan(key, seen) or _containsNan(item, seen)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        if id(value) in seen:
            return False
        seen.add(id(value))
        return any(_containsNan(item, seen) for item in value)
    if isinstance(value, np.ndarray) and value.ndim > 0:
        if np.issubdtype(value.dtype, np.inexact):
            return bool(np.isnan(value).any())
    return False


def _hasMappingError(value: Mapping[object, object]) -> bool:
    for key, item in value.items():
        if not isinstance(key, str):
            continue
        normalized = key.strip().lower()
        if normalized not in {'err', 'error', 'errors', 'fault', 'failure'} and not (
            normalized.startswith('error')
        ):
            continue
        if item is None or item is False:
            continue
        if (
            isinstance(item, (Integral, float, np.floating))
            and not isinstance(item, (bool, np.bool_))
            and item == 0
        ):
            continue
        if isinstance(item, str) and not item.strip():
            continue
        if isinstance(item, (Mapping, list, tuple, set, frozenset)) and len(item) == 0:
            continue
        return True
    return False


def _mappingDecision(nodeId: str, value: Mapping[object, object]) -> GateDecision:
    if _containsNan(value):
        return _makeDecision(nodeId, 'UNKNOWN', f'{nodeId}: gate result contains NaN')
    if _hasMappingError(value):
        return _makeDecision(nodeId, 'ERROR', f'{nodeId}: gate result contains an error')

    statusValue = value.get('status', _MISSING)
    allowedValue = value.get('allowed', _MISSING)
    signals: list[str] = []

    if statusValue is not _MISSING:
        if not isinstance(statusValue, str):
            signals.append('UNKNOWN')
        else:
            status = statusValue.strip().upper()
            if status in ('ALLOW', 'PASS', 'FREE'):
                signals.append('ALLOW')
            elif status == 'UNKNOWN':
                signals.append('UNKNOWN')
            elif status in ('ERROR', 'ERR'):
                signals.append('ERROR')
            elif status in ('BLOCK', 'DENY'):
                signals.append('BLOCK')
            else:
                signals.append('UNKNOWN')

    if allowedValue is not _MISSING:
        if isinstance(allowedValue, bool):
            signals.append('ALLOW' if allowedValue else 'BLOCK')
        elif allowedValue is None:
            signals.append('UNKNOWN')
        elif isinstance(allowedValue, Integral) and not isinstance(
            allowedValue, (bool, np.bool_)
        ):
            signals.append('BLOCK' if allowedValue == 0 else 'UNKNOWN')
        else:
            signals.append('UNKNOWN')

    if not signals:
        status = 'UNKNOWN'
    elif 'ERROR' in signals:
        status = 'ERROR'
    elif 'UNKNOWN' in signals:
        status = 'UNKNOWN'
    elif 'BLOCK' in signals:
        status = 'BLOCK'
    else:
        status = 'ALLOW'
    return _makeDecision(nodeId, status, f'{nodeId}: mapped gate result -> {status}')


def _valueDecision(nodeId: str, value: object) -> GateDecision:
    if isinstance(value, bool):
        return _makeDecision(
            nodeId, 'ALLOW' if value else 'BLOCK', f'{nodeId}: boolean gate result'
        )
    if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
        if value == 1:
            return _makeDecision(nodeId, 'ALLOW', f'{nodeId}: integer gate allow')
        if value == 0:
            return _makeDecision(nodeId, 'BLOCK', f'{nodeId}: integer gate block')
        return _makeDecision(nodeId, 'UNKNOWN', f'{nodeId}: unrecognized integer')
    if value is None or _isNaNScalar(value):
        return _makeDecision(nodeId, 'UNKNOWN', f'{nodeId}: null or NaN gate result')
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized == 'UNKNOWN':
            return _makeDecision(nodeId, 'UNKNOWN', f'{nodeId}: explicit UNKNOWN')
        if normalized in ('ERROR', 'ERR'):
            return _makeDecision(nodeId, 'ERROR', f'{nodeId}: explicit ERROR')
        if normalized in ('BLOCK', 'DENY'):
            return _makeDecision(nodeId, 'BLOCK', f'{nodeId}: explicit BLOCK')
        return _makeDecision(nodeId, 'UNKNOWN', f'{nodeId}: unrecognized string')
    if isinstance(value, Mapping):
        return _mappingDecision(nodeId, value)
    return _makeDecision(nodeId, 'UNKNOWN', f'{nodeId}: unrecognized gate result')


def evaluateHardGate(
    queryVec: np.ndarray,
    nodeId: str,
    obstacleFn: Callable[[np.ndarray, str], object],
) -> GateDecision:
    """Evaluate one obstacle gate without allowing callback mutation or fail-open."""
    _validateQueryArray(queryVec)
    _requireCanonicalText(nodeId, 'nodeId')
    queryCopy = np.array(queryVec, dtype=np.float32, copy=True)
    queryCopy.flags.writeable = False
    try:
        return _valueDecision(nodeId, obstacleFn(queryCopy, nodeId))
    except Exception as exc:
        return _makeDecision(
            nodeId, 'ERROR', f'{nodeId}: obstacle callback raised {type(exc).__name__}'
        )


def appendProvenanceHop(
    chain: tuple[ProvenanceHop, ...], hop: ProvenanceHop
) -> tuple[ProvenanceHop, ...]:
    """Return a new append-only chain, rejecting rewrites, cycles, and bad hops."""
    if not isinstance(chain, tuple) or not isinstance(hop, ProvenanceHop):
        raise ValueError('chain and hop must be provenance tuples/hops')
    if hop.gateStatus != 'ALLOW':
        raise ValueError('only ALLOW hops may be appended')

    seen: set[str] = set()
    previousIndex = -1
    for existing in chain:
        if not isinstance(existing, ProvenanceHop) or existing.gateStatus != 'ALLOW':
            raise ValueError('chain contains an invalid hop')
        _validateHopIndex(existing.hopIndex)
        if existing.nodeId in seen or existing.hopIndex <= previousIndex:
            raise ValueError('chain is not strictly append-only')
        seen.add(existing.nodeId)
        previousIndex = existing.hopIndex

    _validateHopIndex(hop.hopIndex)
    if hop.nodeId in seen:
        raise ValueError('duplicate provenance nodeId')
    if chain and hop.hopIndex <= chain[-1].hopIndex:
        raise ValueError('hopIndex must be strictly increasing')
    return (*chain, hop)


def validateProvenanceChain(
    chain: tuple[ProvenanceHop, ...],
    allowedNodeIds: Collection[str],
    blockedNodeIds: Collection[str],
    rootId: str | None = None,
) -> bool:
    """Return True only for a non-empty, unique, ALLOW-only, linked provenance chain."""
    try:
        if not isinstance(chain, tuple) or not chain:
            return False
        if rootId is not None:
            _requireCanonicalText(rootId, 'rootId')
        allowedSet = set(allowedNodeIds)
        blockedSet = set(blockedNodeIds)
        seen: set[str] = set()
        previousIndex = -1

        for hop in chain:
            if not isinstance(hop, ProvenanceHop) or hop.gateStatus != 'ALLOW':
                return False
            _validateHopIndex(hop.hopIndex)
            _requireCanonicalText(hop.nodeId, 'nodeId')
            if hop.nodeId in seen or hop.nodeId in blockedSet:
                return False
            if hop.nodeId not in allowedSet or hop.hopIndex <= previousIndex:
                return False
            seen.add(hop.nodeId)
            previousIndex = hop.hopIndex

        earlier: set[str] = set()
        for index, hop in enumerate(chain):
            if index == 0:
                if hop.parentId is not None:
                    return False
                if rootId is not None and hop.nodeId != rootId:
                    return False
            else:
                if hop.parentId is None:
                    return False
                _requireCanonicalText(hop.parentId, 'parentId')
                if hop.parentId not in earlier:
                    return False
            earlier.add(hop.nodeId)
        return True
    except (TypeError, ValueError):
        return False


def _edgeEndpoints(edge: object) -> tuple[object, object]:
    getter = edge.get if isinstance(edge, Mapping) else lambda key: getattr(edge, key, None)
    src = next((getter(k) for k in ('srcId', 'sourceNodeId', 'sourceId', 'srcNodeId', 'src') if getter(k) is not None), None)
    dst = next((getter(k) for k in ('dstId', 'targetNodeId', 'targetId', 'dstNodeId', 'dst') if getter(k) is not None), None)
    return src, dst


def _buildParentMap(
    index: MidLandDotIndex, bridge: ReadOnlyBridgeIndex | None
) -> tuple[dict[str, str], bool]:
    parentMap: dict[str, str] = {}
    fault = False
    for parentId, node in index.nodes.items():
        if not _isCanonicalText(parentId) or not isinstance(node, MidLandDotNode):
            fault = True
            continue
        for childId in node.children:
            if not _isCanonicalText(childId) or childId == parentId:
                fault = True
                continue
            parentMap.setdefault(childId, parentId)

    if bridge is not None:
        nodeIds = list(index.nodes)
        if index.rootId not in index.nodes:
            nodeIds.insert(0, index.rootId)
        for nodeId in nodeIds:
            try:
                neighbors = lookupBridgeNeighbors(bridge, nodeId)
                for edge in neighbors:
                    sourceId, targetId = _edgeEndpoints(edge)
                    if not _isCanonicalText(sourceId) or not _isCanonicalText(targetId):
                        fault = True
                        continue
                    if (
                        sourceId in index.nodes
                        and targetId in index.nodes
                        and sourceId != targetId
                    ):
                        parentMap.setdefault(targetId, sourceId)
            except Exception:
                fault = True
    return parentMap, fault


def runHardGatePrunedSearch(
    queryVec: np.ndarray,
    index: MidLandDotIndex,
    geometries: Mapping[str, BranchGeometry],
    obstacleFn: Callable[[np.ndarray, str], object],
    bridge: ReadOnlyBridgeIndex | None = None,
    cfg: GravityAstarConfig = GravityAstarConfig(),
) -> HardGatePrunedResult:
    """Run gravity A* with per-node hard gates and fail-closed provenance."""
    _validateQueryArray(queryVec, dim=index.dim, unit=True)
    if not callable(obstacleFn):
        raise TypeError('obstacleFn must be callable')

    rootDecision = evaluateHardGate(queryVec, index.rootId, obstacleFn)
    if not rootDecision.allowed:
        emptySearch = AstarSearchResult((), (), 0, 1, ())
        provenance = ProvenanceChain(
            (), (), False, False, False, (index.rootId,)
        )
        return HardGatePrunedResult(
            emptySearch,
            provenance,
            (rootDecision,),
            (index.rootId,),
            True,
            True,
        )

    decisionByNode: dict[str, GateDecision] = {index.rootId: rootDecision}
    decisionOrder: list[GateDecision] = [rootDecision]
    prunedSet: set[str] = set()
    prunedOrder: list[str] = []
    invalidGateFault = False

    def nodePruneFn(nodeId: str) -> bool:
        nonlocal invalidGateFault
        if not _isCanonicalText(nodeId):
            invalidGateFault = True
            return True
        decision = decisionByNode.get(nodeId)
        if decision is None:
            try:
                decision = evaluateHardGate(queryVec, nodeId, obstacleFn)
            except Exception as exc:
                invalidGateFault = True
                decision = _makeDecision(
                    nodeId,
                    'ERROR',
                    f'{nodeId}: gate evaluation raised {type(exc).__name__}',
                )
            decisionByNode[nodeId] = decision
            decisionOrder.append(decision)
            if not decision.allowed and nodeId not in prunedSet:
                prunedSet.add(nodeId)
                prunedOrder.append(nodeId)
        return not decision.allowed

    searchResult = runGravityAstarSearch(
        queryVec,
        index,
        geometries,
        bridge=bridge,
        cfg=cfg,
        nodePruneFn=nodePruneFn,
    )

    parentMap, parentMapFault = _buildParentMap(index, bridge)
    chainTuple: tuple[ProvenanceHop, ...] = ()
    chainNodeSet: set[str] = set()
    provenanceFault = False
    traceFault = False

    for step in searchResult.trace:
        nodeId = getattr(step, 'nodeId', None)
        if not _isCanonicalText(nodeId):
            traceFault = True
            continue
        if not (
            bool(getattr(step, 'passedCone', False))
            and bool(getattr(step, 'passedBall', False))
        ):
            continue
        decision = decisionByNode.get(nodeId)
        if decision is None:
            traceFault = True
            continue
        if not decision.allowed or nodeId in prunedSet or nodeId in chainNodeSet:
            continue

        if nodeId == index.rootId:
            parentId = None
        else:
            parentId = parentMap.get(nodeId)
            if parentId is None and chainTuple:
                parentId = chainTuple[-1].nodeId
            if parentId is None or parentId not in chainNodeSet or parentId == nodeId:
                provenanceFault = True
                break

        try:
            hop = ProvenanceHop(
                len(chainTuple), nodeId, parentId, decision.status
            )
            chainTuple = appendProvenanceHop(chainTuple, hop)
            chainNodeSet.add(nodeId)
        except ValueError:
            provenanceFault = True
            break

    decisions = tuple(decisionOrder)
    prunedNodeIds = tuple(prunedOrder)
    hasFault = invalidGateFault or any(
        decision.status in ('UNKNOWN', 'ERROR') for decision in decisions
    )
    stageAPassed = not hasFault and len(searchResult.selectedLeafIds) > 0
    stageCPassed = stageAPassed
    allowedSet = {decision.nodeId for decision in decisions if decision.allowed}
    blockedSet = set(prunedNodeIds)
    isValid = (
        not provenanceFault
        and not traceFault
        and not parentMapFault
        and not invalidGateFault
        and validateProvenanceChain(
            chainTuple, allowedSet, blockedSet, rootId=index.rootId
        )
        and len(searchResult.selectedLeafIds) > 0
    )
    provenance = ProvenanceChain(
        chainTuple,
        tuple(hop.nodeId for hop in chainTuple),
        isValid,
        stageAPassed,
        stageCPassed,
        prunedNodeIds,
    )
    return HardGatePrunedResult(
        searchResult,
        provenance,
        decisions,
        prunedNodeIds,
        not stageAPassed,
        not stageCPassed,
    )