"""V2-04 gravity-guided branch selection with diagonal ellipsoidal A*."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from numbers import Integral

import numpy as np

from intraRag.v2.bridgeIndex import ReadOnlyBridgeIndex, lookupBridgeNeighbors
from intraRag.v2.midlandPointer import MidLandDotIndex


def _finite(name: str, value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _edgeEndpoints(edge: object) -> tuple[str | None, str | None]:
    get = edge.get if isinstance(edge, Mapping) else lambda key: getattr(edge, key, None)
    srcKeys = ("srcId", "sourceId", "srcNodeId", "sourceNodeId", "fromId", "srcLeafId", "sourceLeafId", "source", "src", "from")
    dstKeys = ("dstId", "targetId", "dstNodeId", "targetNodeId", "toId", "dstLeafId", "targetLeafId", "target", "dst", "to", "neighborId")
    src = next((v for key in srcKeys if isinstance((v := get(key)), str)), None)
    dst = next((v for key in dstKeys if isinstance((v := get(key)), str)), None)
    if is_dataclass(edge):
        for field in fields(edge):
            value = getattr(edge, field.name)
            if not isinstance(value, str):
                continue
            name = field.name.lower()
            if src is None and any(token in name for token in ("src", "source", "from")):
                src = value
            elif dst is None and any(token in name for token in ("dst", "target", "to", "neighbor")):
                dst = value
    if src is None and dst is None and isinstance(edge, (tuple, list)) and len(edge) >= 2:
        src = edge[0] if isinstance(edge[0], str) else None
        dst = edge[1] if isinstance(edge[1], str) else None
    return src, dst


def _asVector(value: object, dim: int) -> np.ndarray | None:
    try:
        vector = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if vector.shape != (dim,) or not bool(np.all(np.isfinite(vector))):
        return None
    return vector


def _cosine(query: np.ndarray, value: object) -> float:
    vector = _asVector(value, query.size)
    if vector is None:
        return 0.0
    denominator = float(np.linalg.norm(query) * np.linalg.norm(vector))
    if denominator <= 0.0 or not math.isfinite(denominator):
        return 0.0
    return min(1.0, max(-1.0, float(np.dot(query, vector)) / denominator))


@dataclass(frozen=True)
class GravityAstarConfig:
    """Validated bounds and costs for gravity-guided A*."""

    schemaVersion: str = "v2.0"
    p: float = 2.0
    eps: float = 0.05
    cosThreshold: float = -1.0
    coneRadius: float = 2.0
    lambdaHub: float = 0.05
    maxHops: int = 3
    topK: int = 3
    maxOpenNodes: int = 128

    def __post_init__(self) -> None:
        if not isinstance(self.schemaVersion, str):
            raise ValueError("schemaVersion must be a string")
        values = {name: _finite(name, getattr(self, name)) for name in ("p", "eps", "cosThreshold", "coneRadius", "lambdaHub")}
        if values["p"] <= 0.0 or values["eps"] <= 0.0 or values["coneRadius"] <= 0.0:
            raise ValueError("p, eps, and coneRadius must be > 0")
        if not -1.0 <= values["cosThreshold"] <= 1.0:
            raise ValueError("cosThreshold must be in [-1, 1]")
        if values["lambdaHub"] < 0.0:
            raise ValueError("lambdaHub must be >= 0")
        for name, low, high in (("maxHops", 1, 3), ("topK", 1, None), ("maxOpenNodes", 1, None)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < low or (high is not None and value > high):
                raise ValueError(f"{name} is outside its allowed integer bounds")


@dataclass(frozen=True)
class BranchGeometry:
    """Read-only diagonal branch ellipsoid and static hubness."""

    nodeId: str
    diagSigma: np.ndarray
    coneRadius: float
    staticHubness: float

    def __post_init__(self) -> None:
        try:
            diag = np.array(self.diagSigma, dtype=np.float32, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("diagSigma must be a one-dimensional float32 array") from exc
        if diag.ndim != 1 or diag.size == 0 or not bool(np.all(np.isfinite(diag))) or bool(np.any(diag <= 0.0)):
            raise ValueError("diagSigma must be finite, positive, and strictly 1D")
        diag.setflags(write=False)
        radius = _finite("coneRadius", self.coneRadius)
        hubness = _finite("staticHubness", self.staticHubness)
        if radius <= 0.0 or hubness < 0.0:
            raise ValueError("coneRadius must be > 0 and staticHubness >= 0")
        object.__setattr__(self, "diagSigma", diag)
        object.__setattr__(self, "coneRadius", radius)
        object.__setattr__(self, "staticHubness", hubness)


@dataclass(frozen=True)
class AstarTraceStep:
    """One deterministic A* expansion record."""

    nodeId: str
    hop: int
    gravityScore: float
    stepCost: float
    pathCost: float
    passedCone: bool
    passedBall: bool


@dataclass(frozen=True)
class AstarSearchResult:
    """Bounded leaves, aligned anchors, counters, and expansion trace."""

    selectedLeafIds: tuple[str, ...]
    selectedAnchors: tuple[str, ...]
    visitedCount: int
    prunedCount: int
    trace: tuple[AstarTraceStep, ...]


def scoreBranchGravity(query: np.ndarray, muC: np.ndarray, docCountN: int, p: float, eps: float) -> float:
    """Return finite inverse-distance gravity for one branch centroid."""
    queryArray = np.asarray(query, dtype=np.float32)
    if queryArray.ndim != 1 or queryArray.size == 0 or not bool(np.all(np.isfinite(queryArray))):
        raise ValueError("query must be a finite nonempty vector")
    mu = _asVector(muC, queryArray.size)
    if mu is None:
        raise ValueError("muC must be finite and match query")
    pValue, epsValue = _finite("p", p), _finite("eps", eps)
    if pValue <= 0.0 or epsValue <= 0.0:
        raise ValueError("p and eps must be > 0")
    if docCountN < 0:
        raise ValueError("docCountN must be >= 0")
    try:
        dist = max(float(np.linalg.norm(queryArray - mu)), epsValue)
        denom = float(np.linalg.norm(queryArray) * np.linalg.norm(mu))
        cosSim = float(np.clip(np.dot(queryArray, mu) / denom, -1.0, 1.0)) if denom > 0.0 else 0.0
        if not math.isfinite(dist) or not math.isfinite(cosSim):
            raise ValueError("non-finite gravity intermediate")
        gravity = (cosSim / math.pow(dist, pValue)) * math.log1p(docCountN)
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError("gravity evaluation failed") from exc
    if not math.isfinite(gravity):
        raise ValueError("gravity must be finite")
    return float(gravity)


def buildBranchGeometries(index: MidLandDotIndex, bridge: ReadOnlyBridgeIndex | None = None, minSigma: float = 1e-2) -> dict[str, BranchGeometry]:
    """Build float32 diagonal ellipsoids and fixed bridge-in-degree hubness."""
    minSigmaValue = _finite("minSigma", minSigma)
    if minSigmaValue <= 0.0:
        raise ValueError("minSigma must be > 0")
    dim = int(index.dim)
    if dim < 1:
        raise ValueError("index.dim must be positive")
    edgeList = tuple(bridge.edges) if bridge is not None else ()
    totalEdges = max(1, len(edgeList))
    inDegree = {nodeId: 0 for nodeId in index.nodes}
    for edge in edgeList:
        _, target = _edgeEndpoints(edge)
        if target in inDegree:
            inDegree[target] += 1
    geometries: dict[str, BranchGeometry] = {}
    defaultRadius = GravityAstarConfig().coneRadius
    scaleFloor = max(1.0 / math.sqrt(dim), minSigmaValue)
    for nodeId, node in index.nodes.items():
        vectors: list[np.ndarray] = []
        for childId in tuple(node.children or ()):
            child = index.nodes.get(childId)
            vector = _asVector(child.muC, dim) if child is not None else None
            if vector is not None:
                vectors.append(vector)
        for leafId in tuple(node.leafIds or ()):
            leaf = index.leaves.get(leafId)
            vector = _asVector(leaf.vector, dim) if leaf is not None else None
            if vector is not None:
                vectors.append(vector)
        if len(vectors) >= 2:
            samples = np.stack(vectors).astype(np.float32, copy=False)
            diag = np.std(samples, axis=0, dtype=np.float32)
            diag = np.maximum(diag, np.float32(scaleFloor))
        else:
            diag = np.full(dim, scaleFloor, dtype=np.float32)
        diag = np.ascontiguousarray(diag, dtype=np.float32)
        diag.setflags(write=False)
        geometries[nodeId] = BranchGeometry(nodeId, diag, defaultRadius, inDegree[nodeId] / totalEdges)
    return geometries


def _softplus(gravity: float) -> float:
    x = min(-gravity, 50.0)
    return float(max(0.0, x) + math.log1p(math.exp(-abs(x))))


def _branchState(query: np.ndarray, node: object, geom: BranchGeometry | None, cfg: GravityAstarConfig) -> tuple[float, float, bool, bool] | None:
    mu = _asVector(node.muC, query.size)
    if mu is None:
        return None
    cosValue = float(np.clip(np.dot(query, mu), -1.0, 1.0))
    gravity = scoreBranchGravity(query, mu, node.docCountN, cfg.p, cfg.eps)
    hubness = geom.staticHubness if geom is not None else 0.0
    step = _softplus(gravity) + cfg.lambdaHub * hubness
    if not math.isfinite(step):
        return None
    passedCone = cosValue >= cfg.cosThreshold
    passedBall = False
    if geom is not None:
        scaled = (query - mu) / geom.diagSigma
        distance = float(np.sqrt(np.mean(scaled * scaled)))
        effectiveRadius = min(cfg.coneRadius, geom.coneRadius)
        passedBall = math.isfinite(distance) and distance <= effectiveRadius
    return gravity, step, passedCone, passedBall


def runGravityAstarSearch(
    queryVec: np.ndarray,
    index: MidLandDotIndex,
    geometries: Mapping[str, BranchGeometry],
    bridge: ReadOnlyBridgeIndex | None = None,
    cfg: GravityAstarConfig = GravityAstarConfig(),
    nodePruneFn: Callable[[str], bool] | None = None,
) -> AstarSearchResult:
    """Run deterministic best-first A* with zero admissible heuristic."""
    raw = np.asarray(queryVec)
    if raw.dtype != np.dtype(np.float32) or raw.shape != (int(index.dim),):
        raise ValueError("queryVec must be float32[index.dim]")
    if not bool(np.all(np.isfinite(raw))):
        raise ValueError("queryVec must be finite")
    norm = float(np.linalg.norm(raw))
    if not math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError("queryVec must be unit length")
    query = np.array(raw, dtype=np.float32, copy=True)
    query.setflags(write=False)
    if index.rootId not in index.nodes:
        return AstarSearchResult((), (), 0, 0, ())
    dim = int(index.dim)
    candidateLeafIds: set[str] = set()
    anchorByLeaf: dict[str, str] = {}
    trace: list[AstarTraceStep] = []
    visitedCount = 0
    prunedCount = 0
    if nodePruneFn is not None and bool(nodePruneFn(index.rootId)):
        return AstarSearchResult((), (), 0, 1, ())
    bestCost: dict[tuple[str, int], float] = {(index.rootId, 0): 0.0}
    heap: list[tuple[float, str, int, float]] = [(0.0, index.rootId, 0, 0.0)]
    while heap:
        _, nodeId, hop, pathCost = heapq.heappop(heap)
        if pathCost > bestCost.get((nodeId, hop), math.inf):
            continue
        node = index.nodes.get(nodeId)
        if node is None:
            prunedCount += 1
            continue
        visitedCount += 1
        geom = geometries.get(nodeId)
        pruneByCallback = bool(nodePruneFn(nodeId)) if nodePruneFn is not None else False
        state = _branchState(query, node, geom, cfg)
        if state is None:
            gravity, step, passedCone, passedBall = 0.0, 0.0, False, False
        else:
            gravity, step, passedCone, passedBall = state
        trace.append(AstarTraceStep(nodeId, hop, gravity, step, pathCost, passedCone, passedBall))
        if hop > cfg.maxHops or pruneByCallback or state is None or geom is None or not passedCone or not passedBall:
            prunedCount += 1
            continue
        if not node.children and nodeId in index.leaves:
            candidateLeafIds.add(nodeId)
            anchorByLeaf[nodeId] = nodeId
        if hop >= cfg.maxHops:
            continue
        nextIds = {childId for childId in tuple(node.children or ()) if childId in index.nodes and childId != nodeId}
        if bridge is not None:
            for edge in lookupBridgeNeighbors(bridge, nodeId):
                src, dst = _edgeEndpoints(edge)
                neighbor = dst if src == nodeId else src if dst == nodeId else dst
                if isinstance(neighbor, str) and neighbor in index.nodes and neighbor != nodeId:
                    nextIds.add(neighbor)
        for nextId in sorted(nextIds):
            if nodePruneFn is not None and bool(nodePruneFn(nextId)):
                prunedCount += 1
                continue
            childState = _branchState(query, index.nodes[nextId], geometries.get(nextId), cfg)
            newPath = pathCost + (childState[1] if childState is not None else 0.0)
            key = (nextId, hop + 1)
            if newPath >= bestCost.get(key, math.inf) or len(heap) >= cfg.maxOpenNodes:
                continue
            bestCost[key] = newPath
            heapq.heappush(heap, (newPath, nextId, hop + 1, newPath))
    ordered = sorted(candidateLeafIds, key=lambda leafId: (-_cosine(query, index.leaves[leafId].vector), leafId))
    selected = tuple(ordered[: cfg.topK])
    selectedAnchors = tuple(anchorByLeaf.get(leafId, leafId) for leafId in selected)
    return AstarSearchResult(selected, selectedAnchors, visitedCount, prunedCount, tuple(trace))
