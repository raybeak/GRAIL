"""GRAIL V2-08 deterministic multi-hop benchmark (zero-LLM, zero-user-data)."""

from __future__ import annotations

import resource
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .topology import buildStrict2BodyBt
from .midlandPointer import (
    LeafVectorRecord,
    MidLandDotIndex,
    buildMidLandDotIndex,
)
from .gravityAstar import GravityAstarConfig, buildBranchGeometries
from .hardGatePruning import runHardGatePrunedSearch
from .oddBtPilot import OddBtPilotStore
from .balancedTree import BalancedExpansionStore


@dataclass(frozen=True)
class BenchmarkCaseMetrics:
    leafCount: int
    recallAt3: float
    bruteForceRecallAt3: float
    invalidAt3: int
    m13Rebuilds: int
    failOpenCount: int
    pruningRate: float
    minScoreMargin: float
    distinctSiblingLeaves: bool
    tracemallocPeakBytes: int
    osPeakRssBytes: int
    passed: bool


@dataclass(frozen=True)
class BenchmarkSuiteReport:
    cases: tuple[BenchmarkCaseMetrics, ...]
    worstRecallAt3: float
    totalInvalidAt3: int
    totalM13Rebuilds: int
    totalFailOpen: int
    overSmoothingRegressions: int
    maxOsPeakRssBytes: int
    allPassed: bool


def peakOsRssBytes() -> int:
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def independentBruteForceTopK(
    queryVec: np.ndarray,
    index: MidLandDotIndex,
    obstacleFn: Callable[[np.ndarray, str], object],
    topK: int = 3,
) -> tuple[str, ...]:
    query = np.asarray(queryVec)
    if (
        query.ndim != 1
        or query.dtype != np.float32
        or query.shape[0] != index.dim
        or not np.all(np.isfinite(query))
    ):
        raise ValueError("queryVec must be a finite float32 vector matching index.dim")
    queryCopy = query.copy()
    queryCopy.flags.writeable = False

    leaves: list[tuple[float, str]] = []
    stack: list[tuple[str, int]] = [(index.rootId, 0)]
    while stack:
        nodeId, depth = stack.pop()
        try:
            allowed = obstacleFn(queryCopy, nodeId)
            if not (allowed is True or (type(allowed) is int and allowed == 1)):
                continue
        except Exception:
            continue
        node = index.nodes[nodeId]
        if not node.children:
            if nodeId in index.leaves:
                leafVec = index.leaves[nodeId].vector
                cosine = float(
                    np.dot(queryCopy, leafVec)
                    / (
                        max(float(np.linalg.norm(queryCopy)), 1e-12)
                        * max(float(np.linalg.norm(leafVec)), 1e-12)
                    )
                )
                leaves.append((cosine, nodeId))
        elif depth < 3:
            stack.extend((child, depth + 1) for child in reversed(node.children))
    ordered = sorted(leaves, key=lambda item: (-item[0], item[1]))
    return tuple(leafId for _, leafId in ordered[:topK])


def _unit(vector: np.ndarray) -> np.ndarray:
    return (vector / max(float(np.linalg.norm(vector)), 1e-12)).astype(np.float32)


def _leafCosines(query: np.ndarray, index: MidLandDotIndex) -> dict[str, float]:
    queryNorm = max(float(np.linalg.norm(query)), 1e-12)
    return {
        leafId: float(np.dot(query, record.vector))
        / max(queryNorm * float(np.linalg.norm(record.vector)), 1e-12)
        for leafId, record in index.leaves.items()
    }


def _makeLeaf(leafId: str, sourceId: str, shaDigit: int, vector: np.ndarray) -> LeafVectorRecord:
    return LeafVectorRecord(
        leafId=leafId,
        sourceId=sourceId,
        sourceSha256=format(shaDigit % 16, "x") * 64,
        vector=vector,
    )


def runV2BenchmarkSuite(
    dim: int = 4096,
    leafCounts: Sequence[int] = (3, 4, 5, 7),
    seed: int = 20261215,
) -> BenchmarkSuiteReport:
    if dim < 8 or tuple(leafCounts) != (3, 4, 5, 7):
        raise ValueError("dim must be >= 8 and leafCounts must be (3, 4, 5, 7)")

    cases: list[BenchmarkCaseMetrics] = []
    overSmoothingRegressions = 0
    for caseOffset, leafCount in enumerate(leafCounts):
        rng = np.random.default_rng(seed + caseOffset)
        records: list[LeafVectorRecord] = []
        for leafIndex in range(leafCount):
            vector = rng.normal(size=dim).astype(np.float32) * 0.02
            vector[(leafIndex * 7) % dim] += 1.0
            records.append(
                _makeLeaf(f"leaf{leafIndex}", f"src{leafIndex}", leafIndex + 1, _unit(vector))
            )

        if leafCount == 3:
            pilot = OddBtPilotStore(
                records[0], records[1], records[2], expectedDim=dim
            )
            swappedVec = rng.normal(size=dim).astype(np.float32) * 0.02
            swappedVec[3] += 1.0
            burn = pilot.burnAndSwapR2(
                _makeLeaf("leaf1_burned", "src1_burned", 11, _unit(swappedVec))
            )
            m13Rebuilds = burn.m13Rebuilds
            activeIndex = pilot.snapshot().activeIndex
        elif leafCount == 4:
            pilot = OddBtPilotStore(
                records[0], records[1], records[2], expectedDim=dim
            )
            balanced = BalancedExpansionStore(
                pilot, records[1], records[3], expectedDim=dim
            )
            swappedVec = rng.normal(size=dim).astype(np.float32) * 0.02
            swappedVec[5] += 1.0
            burn = balanced.burnAndSwapR4(
                _makeLeaf("leaf3_burned", "src3_burned", 12, _unit(swappedVec))
            )
            m13Rebuilds = burn.m13Rebuilds
            activeIndex = balanced.snapshot().activeIndex
        else:
            tree = buildStrict2BodyBt([record.leafId for record in records])
            activeIndex = buildMidLandDotIndex(tree, records, expectedDim=dim)
            m13Rebuilds = 0

        geometries = buildBranchGeometries(activeIndex)
        config = GravityAstarConfig(
            cosThreshold=-1.0,
            coneRadius=10.0,
            maxHops=3,
            topK=min(3, leafCount),
        )
        activeRecords = [activeIndex.leaves[leafId] for leafId in activeIndex.manifest.leafOrder]
        query1 = _unit(
            0.7 * activeRecords[0].vector
            + 0.25 * activeRecords[1].vector
            + 0.05 * activeRecords[2].vector
        )
        rootChildren = activeIndex.nodes[activeIndex.rootId].children
        blockedNode = rootChildren[1]
        query2 = query1.copy()
        query3 = query1.copy()
        invalidAt3 = 0
        failOpenCount = 0
        tracemalloc.start()
        try:
            result1 = runHardGatePrunedSearch(
                queryVec=query1,
                index=activeIndex,
                geometries=geometries,
                obstacleFn=lambda _query, _nodeId: True,
                cfg=config,
            )
            oracle1 = independentBruteForceTopK(
                query1,
                activeIndex,
                lambda _query, _nodeId: True,
                topK=config.topK,
            )
            result2 = runHardGatePrunedSearch(
                queryVec=query2,
                index=activeIndex,
                geometries=geometries,
                obstacleFn=lambda _query, nodeId, blocked=blockedNode: nodeId != blocked,
                cfg=config,
            )
            oracle2 = independentBruteForceTopK(
                query2,
                activeIndex,
                lambda _query, nodeId, blocked=blockedNode: nodeId != blocked,
                topK=config.topK,
            )
            if result2.searchResult.selectedLeafIds != oracle2:
                invalidAt3 += 1
            blockedDescendants: set[str] = set()
            pending = [blockedNode]
            while pending:
                nodeId = pending.pop()
                if nodeId in activeIndex.leaves:
                    blockedDescendants.add(nodeId)
                pending.extend(activeIndex.nodes[nodeId].children)
            invalidAt3 += len(
                blockedDescendants.intersection(result2.searchResult.selectedLeafIds)
            )
            for fault in (
                "UNKNOWN",
                float("nan"),
                RuntimeError("benchmark obstacle fault"),
            ):
                def faultyObstacle(
                    _query: np.ndarray,
                    nodeId: str,
                    fault: object = fault,
                    target: str = blockedNode,
                ) -> object:
                    if nodeId != target:
                        return True
                    if isinstance(fault, BaseException):
                        raise fault
                    return fault

                result3 = runHardGatePrunedSearch(
                    queryVec=query3,
                    index=activeIndex,
                    geometries=geometries,
                    obstacleFn=faultyObstacle,
                    cfg=config,
                )
                if (
                    not result3.stageAFailClosed
                    or not result3.stageCFailClosed
                ):
                    failOpenCount += 1
        finally:
            _, peakBytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        osPeakRss = peakOsRssBytes()

        selected1 = result1.searchResult.selectedLeafIds
        oracleLength = len(oracle1)
        hits = len(set(selected1).intersection(oracle1))
        recallAt3 = hits / oracleLength if oracleLength else 1.0
        bruteForceRecallAt3 = 1.0
        totalOps = max(1, result2.searchResult.visitedCount + result2.searchResult.prunedCount)
        pruningRate = min(1.0, max(0.0, result2.searchResult.prunedCount / totalOps))
        sortedScores = sorted(_leafCosines(query1, activeIndex).values(), reverse=True)
        margins = [
            upper - lower
            for upper, lower in zip(sortedScores, sortedScores[1:])
            if upper - lower > 0.0
        ]
        minScoreMargin = min(margins[:2], default=0.0)
        distinctSiblingLeaves = True
        for node in activeIndex.nodes.values():
            if len(node.children) == 2:
                left = activeIndex.nodes.get(node.children[0])
                right = activeIndex.nodes.get(node.children[1])
                if left is not None and right is not None:
                    siblingCosine = float(np.dot(left.muC, right.muC))
                    if siblingCosine >= 0.9999:
                        distinctSiblingLeaves = False
                        break
        if not distinctSiblingLeaves:
            overSmoothingRegressions += 1
        passed = (
            recallAt3 >= bruteForceRecallAt3 - 1e-6
            and invalidAt3 == 0
            and m13Rebuilds == 0
            and failOpenCount == 0
            and minScoreMargin > 0.0
            and distinctSiblingLeaves
            and osPeakRss < 250_000_000
        )
        cases.append(
            BenchmarkCaseMetrics(
                leafCount=leafCount,
                recallAt3=recallAt3,
                bruteForceRecallAt3=bruteForceRecallAt3,
                invalidAt3=invalidAt3,
                m13Rebuilds=m13Rebuilds,
                failOpenCount=failOpenCount,
                pruningRate=pruningRate,
                minScoreMargin=minScoreMargin,
                distinctSiblingLeaves=distinctSiblingLeaves,
                tracemallocPeakBytes=int(peakBytes),
                osPeakRssBytes=osPeakRss,
                passed=passed,
            )
        )

    return BenchmarkSuiteReport(
        cases=tuple(cases),
        worstRecallAt3=min(case.recallAt3 for case in cases),
        totalInvalidAt3=sum(case.invalidAt3 for case in cases),
        totalM13Rebuilds=sum(case.m13Rebuilds for case in cases),
        totalFailOpen=sum(case.failOpenCount for case in cases),
        overSmoothingRegressions=overSmoothingRegressions,
        maxOsPeakRssBytes=max(case.osPeakRssBytes for case in cases),
        allPassed=all(case.passed for case in cases),
    )