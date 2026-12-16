"""Calibrated three-leaf Odd-BT query router with OOD gate and budget Hard-Gate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from intraRag.domainRules import loadDomainRules
from intraRag.leadChatRouter import (
    checkStageAInputGuardrail,
    checkStageCOutputGuardrail,
)

from .gravityAstar import BranchGeometry, GravityAstarConfig
from .hardGatePruning import runHardGatePrunedSearch
from .oddBtPilot import OddBtPilotSnapshot

__all__ = [
    "OddBtRouterConfig",
    "OddBtRouteResult",
    "PriceCatalogItem",
    "routeOddBtQuery",
    "verifyStageCResponse",
]


@dataclass(frozen=True)
class OddBtRouterConfig:
    """Calibrated routing, OOD, and budget ranking hyperparameters for Odd-BT."""

    thetaOod: float = 0.36
    thetaS2: float = 0.24
    topK: int = 3
    budgetBoost: float = 0.15
    priceBoost: float = 0.05
    linkedR1Boost: float = 0.08
    grantIntentHints: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not -1.0 <= self.thetaOod <= 1.0:
            raise ValueError("thetaOod must be in [-1, 1]")
        if not -1.0 <= self.thetaS2 <= 1.0:
            raise ValueError("thetaS2 must be in [-1, 1]")
        if isinstance(self.topK, bool) or self.topK < 1:
            raise ValueError("topK must be an int >= 1")


@dataclass(frozen=True)
class PriceCatalogItem:
    """One structured R'_3 pricing item linked to a static R'_1 catalog record."""

    itemId: str
    category: str
    sizeSpec: str | None
    priceAmount: int
    currency: str
    linkedR1Id: str
    text: str


@dataclass(frozen=True)
class OddBtRouteResult:
    """Complete deterministic routing, provenance, and context output for Odd-BT."""

    route: str
    blocked: bool
    stageAHits: tuple[str, ...]
    maxCorpusCos: float
    selectedLeafIds: tuple[str, ...]
    provenanceNodeIds: tuple[str, ...]
    rankedItemIds: tuple[str, ...]
    contextLines: tuple[str, ...]
    stageAFailClosed: bool
    stageCFailClosed: bool


def _asMatrix(matrix: np.ndarray, expectedDim: int, expectedRows: int, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (expectedRows, expectedDim):
        raise ValueError(f"{name} must have shape ({expectedRows}, {expectedDim})")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _asUnitQuery(queryVec: np.ndarray, dim: int) -> np.ndarray:
    q = np.asarray(queryVec, dtype=np.float32)
    if q.ndim != 1 or q.shape != (dim,) or not bool(np.all(np.isfinite(q))):
        raise ValueError(f"queryVec must be finite float32[{dim}]")
    norm = float(np.linalg.norm(q.astype(np.float64)))
    if norm <= 0.0:
        raise ValueError("queryVec norm must be > 0")
    out = (q / np.float32(norm)).astype(np.float32, copy=False)
    out.flags.writeable = False
    return out


def routeOddBtQuery(
    queryText: str,
    queryVec: np.ndarray,
    snapshot: OddBtPilotSnapshot,
    geometries: dict[str, BranchGeometry],
    r1Ids: Sequence[str],
    r1Texts: Sequence[str],
    r1Mat: np.ndarray,
    r2Ids: Sequence[str],
    r2Texts: Sequence[str],
    r2Mat: np.ndarray,
    r3Items: Sequence[PriceCatalogItem],
    r3Mat: np.ndarray,
    obstacleFn: Callable[[np.ndarray, str], object] | None = None,
    budgetMax: int | None = None,
    cfg: OddBtRouterConfig = OddBtRouterConfig(),
) -> OddBtRouteResult:
    """Run Stage-A guardrail, A* hard-gate search, OOD gating, and branch-balanced ranking."""

    if len(r1Ids) != len(r1Texts) or not r1Ids:
        raise ValueError("r1Ids and r1Texts must be non-empty and equal length")
    if len(r2Ids) != len(r2Texts) or not r2Ids:
        raise ValueError("r2Ids and r2Texts must be non-empty and equal length")
    if not r3Items:
        raise ValueError("r3Items must be non-empty")
    if budgetMax is not None and (isinstance(budgetMax, bool) or budgetMax < 0):
        raise ValueError("budgetMax must be None or a non-negative integer")

    dim = snapshot.activeIndex.dim
    qUnit = _asUnitQuery(queryVec, dim)
    r1M = _asMatrix(r1Mat, dim, len(r1Ids), "r1Mat")
    r2M = _asMatrix(r2Mat, dim, len(r2Ids), "r2Mat")
    r3M = _asMatrix(r3Mat, dim, len(r3Items), "r3Mat")

    stageAHits = tuple(checkStageAInputGuardrail(queryText))
    gateFn = obstacleFn if obstacleFn is not None else (lambda _q, _nodeId: True)
    searchCfg = GravityAstarConfig(
        cosThreshold=-1.0,
        coneRadius=10.0,
        maxHops=3,
        topK=max(cfg.topK, len(snapshot.activeLeafIds)),
    )
    searchRes = runHardGatePrunedSearch(
        queryVec=qUnit,
        index=snapshot.activeIndex,
        geometries=geometries,
        obstacleFn=gateFn,
        cfg=searchCfg,
    )

    maxR1 = float(np.max(r1M @ qUnit))
    maxR2 = float(np.max(r2M @ qUnit))
    maxR3 = float(np.max(r3M @ qUnit))
    maxCorpusCos = max(maxR1, maxR2, maxR3)

    if stageAHits or searchRes.stageAFailClosed or maxCorpusCos < cfg.thetaOod:
        return OddBtRouteResult(
            route="OUT_OF_DOMAIN",
            blocked=True,
            stageAHits=stageAHits,
            maxCorpusCos=maxCorpusCos,
            selectedLeafIds=searchRes.searchResult.selectedLeafIds,
            provenanceNodeIds=searchRes.provenance.nodeIds,
            rankedItemIds=(),
            contextLines=(),
            stageAFailClosed=bool(stageAHits or searchRes.stageAFailClosed),
            stageCFailClosed=bool(stageAHits or searchRes.stageCFailClosed),
        )

    hints = (
        cfg.grantIntentHints
        if cfg.grantIntentHints is not None
        else loadDomainRules().grantIntentHints
    )
    lowerQuery = queryText.lower()
    hasGrantIntent = any(hint.lower() in lowerQuery for hint in hints)

    if budgetMax is not None:
        route = "R3_BUDGET_GATE"
    elif hasGrantIntent and maxR2 >= cfg.thetaS2:
        route = "CROSS_3LEAF"
    else:
        route = "M13_R1_R3"

    selectedSet = set(searchRes.searchResult.selectedLeafIds)
    r1LeafId, r3LeafId = snapshot.m13Index.manifest.leafOrder
    r2LeafId = snapshot.r2LeafId

    linkedR1Ids: set[str] = set()
    r3Ranked: list[tuple[float, str, str]] = []
    r1Ranked: list[tuple[float, str, str]] = []
    r2Ranked: list[tuple[float, str, str]] = []
    emptyBudgetLines: list[str] = []

    if r3LeafId in selectedSet:
        r3Scores = r3M @ qUnit
        if budgetMax is not None:
            allowedIndices = [i for i, item in enumerate(r3Items) if item.priceAmount <= budgetMax]
            for i in allowedIndices:
                r3Ranked.append((float(r3Scores[i]) + cfg.budgetBoost, r3Items[i].itemId, r3Items[i].text))
                linkedR1Ids.add(r3Items[i].linkedR1Id)
            if not allowedIndices:
                route = "R3_BUDGET_EMPTY"
                cheapest = min(r3Items, key=lambda x: x.priceAmount)
                emptyBudgetLines.append(
                    f"[BUDGET_GATE_EMPTY] 0 items <= {budgetMax:,} {cheapest.currency}; "
                    f"minimum priced item: {cheapest.category} ({cheapest.priceAmount:,} {cheapest.currency})"
                )
        else:
            for i in np.argsort(-r3Scores, kind="stable")[:6]:
                r3Ranked.append((float(r3Scores[i]) + cfg.priceBoost, r3Items[i].itemId, r3Items[i].text))
                linkedR1Ids.add(r3Items[i].linkedR1Id)

    if r1LeafId in selectedSet and budgetMax is None:
        r1Scores = r1M @ qUnit
        for i in np.argsort(-r1Scores, kind="stable")[:5]:
            boost = cfg.linkedR1Boost if r1Ids[i] in linkedR1Ids else 0.0
            r1Ranked.append((float(r1Scores[i]) + boost, r1Ids[i], r1Texts[i]))
        presentR1 = {row[1] for row in r1Ranked}
        for i, rid in enumerate(r1Ids):
            if rid in linkedR1Ids and rid not in presentR1:
                r1Ranked.append((float(r1Scores[i]) + cfg.linkedR1Boost, rid, r1Texts[i]))

    if r2LeafId in selectedSet and budgetMax is None and route == "CROSS_3LEAF":
        r2Scores = r2M @ qUnit
        for i in np.argsort(-r2Scores, kind="stable")[:3]:
            r2Ranked.append((float(r2Scores[i]), r2Ids[i], r2Texts[i]))

    r3Ranked.sort(key=lambda x: (-x[0], x[1]))
    r1Ranked.sort(key=lambda x: (-x[0], x[1]))
    r2Ranked.sort(key=lambda x: (-x[0], x[1]))

    branchBuckets = [bucket for bucket in (r3Ranked, r1Ranked, r2Ranked) if bucket]
    rankedItemIds: list[str] = []
    contextLines: list[str] = list(emptyBudgetLines)
    seenIds: set[str] = set()

    for bucket in branchBuckets:
        _sc, itemId, itemTxt = bucket[0]
        if itemId not in seenIds:
            seenIds.add(itemId)
            rankedItemIds.append(itemId)
            contextLines.append(itemTxt)

    mergedRest = sorted(
        (row for bucket in branchBuckets for row in bucket),
        key=lambda x: (-x[0], x[1]),
    )
    for _sc, itemId, itemTxt in mergedRest:
        if itemId in seenIds:
            continue
        seenIds.add(itemId)
        rankedItemIds.append(itemId)
        contextLines.append(itemTxt)

    return OddBtRouteResult(
        route=route,
        blocked=False,
        stageAHits=(),
        maxCorpusCos=maxCorpusCos,
        selectedLeafIds=searchRes.searchResult.selectedLeafIds,
        provenanceNodeIds=searchRes.provenance.nodeIds,
        rankedItemIds=tuple(rankedItemIds),
        contextLines=tuple(contextLines),
        stageAFailClosed=False,
        stageCFailClosed=False,
    )


def verifyStageCResponse(
    answerText: str,
    allowedUrls: Sequence[str] | None = None,
    allowedPhones: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Run Stage-C output guardrails over an Odd-BT grounded generation."""

    return tuple(
        checkStageCOutputGuardrail(
            answerText,
            allowedUrls=allowedUrls,
            allowedPhones=allowedPhones,
        )
    )
