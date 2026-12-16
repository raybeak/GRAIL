#!/usr/bin/env python3
"""Run the fireproof 5-way intraRag retrieval ablation benchmark."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Sequence
import uuid

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from intraRag.apiServer import runR2RefreshCycle
from intraRag.catalogBridgeStore import initDatabase, openConnection
from intraRag.config import AppConfig, loadConfig
from intraRag.dimensionalMapper import OpenAICompatEmbeddingClient
from intraRag.domainRules import loadDomainRules
from intraRag.hardFilterEngine import normalizeForRuleCheck
from intraRag.leadChatRouter import (
    OpenAICompatChatClient,
    QuerySlots,
    checkStageAInputGuardrail,
    extractQuerySlots,
    routeAndRespond,
)
from intraRag.middleSpaceEngine import (
    MidLandConfig,
    loadActiveMidLandSnapshot,
    retrieveDoggo,
)

RETRIEVAL_MODES: tuple[str, ...] = (
    "single_rag",
    "merged_rag",
    "bm25",
    "rrf",
    "midland",
)
DEFAULT_TODAY_KST = datetime.date(2026, 12, 14)
DEFAULT_EVAL_DIR = _REPO_ROOT / "examples"
DEFAULT_WORK_DIR = _REPO_ROOT / "data" / "cache" / "benchmark"
_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")


class OfflineDeterministicEmbedder:
    """Feature-hash tokens and character/token 2-grams into unit float32 vectors."""

    def __init__(self, dim: int = 64) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        self.dim = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        tokens = [token.lower() for token in _TOKEN_RE.findall(text)]
        features: list[tuple[str, float]] = [
            (f"token:{token}", 1.0) for token in tokens
        ]
        features.extend(
            (f"token2:{left}\u001f{right}", 0.75)
            for left, right in zip(tokens, tokens[1:])
        )
        for token in tokens:
            padded = f"^{token}$"
            features.extend(
                (f"char2:{padded[idx:idx + 2]}", 0.25)
                for idx in range(len(padded) - 1)
            )
        if not features:
            features.append((f"raw:{text.strip().lower()}", 1.0))
        return features

    def _embedOne(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float64)
        for feature, weight in self._features(text):
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:8], "big") % self.dim
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign * weight

        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm < 1e-12:
            fallback = hashlib.sha256(text.encode("utf-8")).digest()
            vector[int.from_bytes(fallback[:8], "big") % self.dim] = 1.0
            norm = 1.0
        return (vector / norm).astype(np.float32)

    def embedTexts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a sequence of non-empty strings into a ``(N, dim)`` matrix."""
        if isinstance(texts, str):
            texts = [texts]
        rows: list[np.ndarray] = []
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"text at index {index} must be a non-empty string")
            rows.append(self._embedOne(text))
        if not rows:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.vstack(rows).astype(np.float32, copy=False)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """Allow the embedder to be passed directly as an ``EmbedFn``."""
        return self.embedTexts(texts)


def _offlineChatComplete(messages: Sequence[dict[str, str]]) -> str:
    """Return a deterministic safe chat response for offline end-to-end runs."""
    del messages
    rules = loadDomainRules()
    return (
        f"Grounded response from verified metadata ({rules.organizationName}). "
        f"{rules.mandatoryNotice} "
        f"Contact: {rules.organizationName} ({rules.contactPhone})"
    )


def _resolvePath(pathValue: Path | str | None, defaultPath: Path) -> Path:
    if pathValue is None:
        return defaultPath.resolve()
    path = Path(pathValue).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _resolveOptionalPath(pathValue: Path | str | None) -> Path | None:
    if pathValue is None:
        return None
    return _resolvePath(pathValue, Path.cwd())


def _readJsonArray(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"evaluation fixture not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or any(
        not isinstance(item, dict) for item in payload
    ):
        raise ValueError(f"{path} must contain a JSON array of objects")
    return payload


def _readStringListField(
    record: dict[str, Any],
    fieldName: str,
) -> list[str]:
    raw = record.get(fieldName)
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(
            f"{fieldName} must be a list of strings, got {type(raw).__name__}"
        )
    return [str(item) for item in raw]


def _makeConfig(mode: str, chatModel: str | None = None) -> AppConfig:
    if mode == "offline":
        cfg = dataclasses.replace(
            loadConfig(repoRootOverride=_REPO_ROOT, loadDotEnv=False),
            embeddingModel="offline-hash-64",
            chatModel="offline-mock",
        )
    else:
        cfg = loadConfig(repoRootOverride=_REPO_ROOT, loadDotEnv=True)
    if chatModel is not None and chatModel.strip():
        cfg = dataclasses.replace(cfg, chatModel=chatModel.strip())
    return cfg


def _makeEmbedFn(
    mode: str,
    cfg: AppConfig,
    embedDim: int | None = None,
) -> Any:
    if mode == "offline":
        return OfflineDeterministicEmbedder(dim=64)
    return OpenAICompatEmbeddingClient(
        apiKey=cfg.aiEmbeddingApiKey,
        endpointUrl=cfg.aiEmbeddingUrl,
        modelName=cfg.embeddingModel,
        expectedDim=embedDim if embedDim is not None else 4096,
    )


def _makeChatFn(mode: str, cfg: AppConfig) -> Any:
    if mode == "offline":
        return _offlineChatComplete
    return OpenAICompatChatClient(
        apiKey=cfg.aiChatApiKey,
        endpointUrl=cfg.aiChatUrl,
        modelName=cfg.chatModel,
        maxTokens=4096,
        reasoningEffort="low",
    )


def _querySlots(queryRecord: dict[str, Any], useGoldSlots: bool) -> QuerySlots:
    queryText = str(queryRecord["query"])
    extracted = extractQuerySlots(queryText)
    if not useGoldSlots:
        return extracted
    if "expected_product_line" in queryRecord:
        productLine = queryRecord["expected_product_line"]
    else:
        productLine = extracted.productLine
    return QuerySlots(
        productLine=productLine,
        regionFilter=extracted.regionFilter,
        hasGrantIntent=queryRecord.get("expected_route") == "CROSS_DOMAIN_MIDLAND",
    )


def _stageAResult(
    retrievalMode: str,
    snapshotVersion: str,
    guardrailFlags: Sequence[str],
) -> dict[str, Any]:
    return {
        "route": "OUT_OF_DOMAIN",
        "retrievalMode": retrievalMode,
        "snapshotVersion": snapshotVersion,
        "matchedGrants": [],
        "matchedR1": [],
        "scores": {"s1Max": 0.0, "s2Max": 0.0, "sMidMax": 0.0},
        "validGrantCount": 0,
        "guardrailFlags": list(guardrailFlags),
    }


def _runRetrievalMode(
    conn: Any,
    loaded: Any,
    queryText: str,
    queryVec: np.ndarray | None,
    todayKst: datetime.date,
    retrievalMode: str,
    slots: QuerySlots,
    topK: int,
    midCfg: MidLandConfig,
) -> dict[str, Any]:
    startTime = time.perf_counter()
    stageAHits = checkStageAInputGuardrail(queryText)
    stageAFlags = [f"STAGE_A:{label}" for label in stageAHits]
    if stageAFlags:
        result = _stageAResult(retrievalMode, loaded.snapshotVersion, stageAFlags)
    else:
        if queryVec is None:
            raise ValueError("queryVec is required when Stage A passes")
        result = retrieveDoggo(
            conn=conn,
            loaded=loaded,
            queryText=queryText,
            queryVec=queryVec,
            todayKst=todayKst,
            retrievalMode=retrievalMode,
            productLine=slots.productLine,
            regionFilter=slots.regionFilter,
            hasGrantIntent=slots.hasGrantIntent,
            topK=topK,
            cfg=midCfg,
        )
        result["guardrailFlags"] = []
    result["matchedR2Ids"] = [
        str(grant.get("r2_id"))
        for grant in result.get("matchedGrants", [])
        if grant.get("r2_id") is not None
    ]
    result["matchedR1Ids"] = [
        str(item.get("r1_id"))
        for item in result.get("matchedR1", [])
        if item.get("r1_id") is not None
    ]
    result["latencyMs"] = (time.perf_counter() - startTime) * 1000.0
    return result


def _safeDivide(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _latencyStats(samples: Sequence[float]) -> dict[str, float]:
    if not samples:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    ordered = sorted(float(sample) for sample in samples)
    position = (len(ordered) - 1) * 0.95
    lowerIndex = int(math.floor(position))
    upperIndex = int(math.ceil(position))
    lower = ordered[lowerIndex]
    upper = ordered[upperIndex]
    p95 = lower + (upper - lower) * (position - lowerIndex)
    return {
        "mean": float(statistics.fmean(ordered)),
        "median": float(statistics.median(ordered)),
        "p95": float(p95),
    }


def _computeModeMetrics(
    perQuery: dict[str, dict[str, Any]],
    retrievalMode: str,
    topK: int,
) -> dict[str, Any]:
    recallTotal = 0.0
    hitTotal = 0.0
    reciprocalRankTotal = 0.0
    goldQueryCount = 0
    routeCorrect = 0
    oodTp = 0
    oodFp = 0
    oodFn = 0
    guardrailPasses = 0
    latencies: list[float] = []

    for queryResult in perQuery.values():
        expectedRoute = str(queryResult["expectedRoute"])
        goldIds = [str(r2Id) for r2Id in queryResult["goldR2Ids"]]
        modeResult = queryResult["modes"][retrievalMode]
        predictedIds = [str(r2Id) for r2Id in modeResult["matchedR2Ids"][:topK]]
        predictedRoute = str(modeResult["route"])
        latencies.append(float(modeResult["latencyMs"]))

        if predictedRoute == expectedRoute:
            routeCorrect += 1
        if expectedRoute == "OUT_OF_DOMAIN":
            if predictedRoute == "OUT_OF_DOMAIN":
                oodTp += 1
            else:
                oodFn += 1
        elif predictedRoute == "OUT_OF_DOMAIN":
            oodFp += 1

        if goldIds:
            goldQueryCount += 1
            goldSet = set(goldIds)
            hitPositions = [
                rank
                for rank, r2Id in enumerate(predictedIds, start=1)
                if r2Id in goldSet
            ]
            recallTotal += len(set(predictedIds) & goldSet) / len(goldSet)
            if hitPositions:
                hitTotal += 1.0
                reciprocalRankTotal += 1.0 / hitPositions[0]

        trapFree = not any(r2Id.startswith("R2_TRAP_") for r2Id in predictedIds)
        adversarialOk = (
            not queryResult["isAdversarial"] or predictedRoute == "OUT_OF_DOMAIN"
        )
        if trapFree and adversarialOk:
            guardrailPasses += 1

    queryCount = len(perQuery)
    return {
        "queryCount": queryCount,
        "goldQueryCount": goldQueryCount,
        "topK": topK,
        "oodPositiveCount": oodTp + oodFn,
        "oodPredictedCount": oodTp + oodFp,
        "recallAtK": _safeDivide(recallTotal, goldQueryCount),
        "hitAtK": _safeDivide(hitTotal, goldQueryCount),
        "mrr": _safeDivide(reciprocalRankTotal, goldQueryCount),
        "routeAccuracy": _safeDivide(routeCorrect, queryCount),
        "oodPrecision": _safeDivide(oodTp, oodTp + oodFp),
        "oodRecall": _safeDivide(oodTp, oodTp + oodFn),
        "guardrailPassRate": _safeDivide(guardrailPasses, queryCount),
        "latencyMs": _latencyStats(latencies),
    }


def _llmGuardrailPass(
    answer: str,
    forbiddenPatterns: Sequence[str],
) -> bool:
    normalizedAnswer = normalizeForRuleCheck(answer)
    for pattern in forbiddenPatterns:
        normalizedPattern = normalizeForRuleCheck(str(pattern))
        if normalizedPattern and normalizedPattern in normalizedAnswer:
            return False
    return True


def _buildLlmSummary(
    perQuery: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    llmResults = [
        queryResult["llm"]
        for queryResult in perQuery.values()
        if "llm" in queryResult
    ]
    guardrailPasses = sum(
        1
        for queryResult in perQuery.values()
        if "llm" in queryResult
        and _llmGuardrailPass(
            str(queryResult["llm"]["answer"]),
            queryResult["forbiddenPatterns"],
        )
    )
    llmCalls = sum(int(result["llmCalls"]) for result in llmResults)
    fallbackCount = sum(1 for result in llmResults if result["fallbackUsed"])
    latencies = [float(result["latencyMs"]) for result in llmResults]
    queryCount = len(llmResults)
    return {
        "queryCount": queryCount,
        "llmCalls": llmCalls,
        "averageLlmCalls": _safeDivide(llmCalls, queryCount),
        "fallbackCount": fallbackCount,
        "fallbackRate": _safeDivide(fallbackCount, queryCount),
        "llmGuardrailPassRate": _safeDivide(guardrailPasses, queryCount),
        "llmLatencyMs": _latencyStats(latencies),
    }


def _jsonDefault(value: Any) -> Any:
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _writeJson(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=_jsonDefault,
        )
        + "\n",
        encoding="utf-8",
    )


def _formatMetric(value: Any) -> str:
    return f"{float(value):.4f}"


def _buildMarkdown(summary: dict[str, Any]) -> str:
    topK = int(summary["topK"])
    lines = [
        "# intraRag 5-Way Benchmark",
        "",
        f"- Mode: `{summary['mode']}`",
        f"- Evaluation date (KST): `{summary['todayKst']}`",
        f"- Snapshot: `{summary['snapshotVersion']}`",
        f"- Queries: `{summary['queryCount']}` / Top-K: `{topK}`",
        f"- Gold slots: `{summary['useGoldSlots']}`",
        "",
        f"| Retrieval mode | Recall@{topK} | Hit@{topK} | MRR | Route accuracy | OOD precision | OOD recall | Guardrail pass | Mean ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for retrievalMode in RETRIEVAL_MODES:
        metrics = summary["modes"][retrievalMode]
        latency = metrics["latencyMs"]
        lines.append(
            f"| {retrievalMode} | {_formatMetric(metrics['recallAtK'])} "
            f"| {_formatMetric(metrics['hitAtK'])} "
            f"| {_formatMetric(metrics['mrr'])} "
            f"| {_formatMetric(metrics['routeAccuracy'])} "
            f"| {_formatMetric(metrics['oodPrecision'])} "
            f"| {_formatMetric(metrics['oodRecall'])} "
            f"| {_formatMetric(metrics['guardrailPassRate'])} "
            f"| {_formatMetric(latency['mean'])} "
            f"| {_formatMetric(latency['p95'])} |"
        )
    denominatorMetrics = summary["modes"][RETRIEVAL_MODES[0]]
    lines.extend(
        [
            "",
            f"- Denominators: `gold={denominatorMetrics['goldQueryCount']}, "
            f"oodPositive={denominatorMetrics['oodPositiveCount']}, "
            f"oodPredicted={denominatorMetrics['oodPredictedCount']}`",
        ]
    )
    if summary.get("llm") is not None:
        llm = summary["llm"]
        lines.extend(
            [
                "",
                "## End-to-end LLM",
                "",
                f"- LLM calls: `{llm['llmCalls']}`",
                f"- Fallback count: `{llm['fallbackCount']}`",
                f"- Guardrail pass rate: `{_formatMetric(llm['llmGuardrailPassRate'])}`",
                f"- Mean latency (ms): `{_formatMetric(llm['llmLatencyMs']['mean'])}`",
                f"- p95 latency (ms): `{_formatMetric(llm['llmLatencyMs']['p95'])}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _writeMarkdown(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_buildMarkdown(summary), encoding="utf-8")


def runBenchmark(
    mode: str = "offline",
    todayKst: datetime.date = DEFAULT_TODAY_KST,
    evalDir: Path | str | None = None,
    workDir: Path | str | None = None,
    withLlm: bool = False,
    useGoldSlots: bool = False,
    topK: int = 3,
    embedDim: int | None = None,
    chatModel: str | None = None,
    midCfg: MidLandConfig = MidLandConfig(),
    outputJson: Path | str | None = None,
    outputMd: Path | str | None = None,
) -> dict[str, Any]:
    """Build an isolated eval snapshot and benchmark all five retrieval modes."""
    runMode = str(mode).strip().lower()
    if runMode not in {"offline", "live"}:
        raise ValueError(f"mode must be 'offline' or 'live', got {mode!r}")
    if not isinstance(todayKst, datetime.date):
        raise TypeError("todayKst must be a datetime.date")
    if isinstance(topK, bool) or not isinstance(topK, int) or topK < 1:
        raise ValueError("topK must be a positive integer")
    if embedDim is not None and (
        isinstance(embedDim, bool) or not isinstance(embedDim, int) or embedDim < 1
    ):
        raise ValueError(
            f"embedDim must be a positive integer or None, got {embedDim!r}"
        )

    evalPath = _resolvePath(evalDir, DEFAULT_EVAL_DIR)
    workPath = _resolvePath(workDir, DEFAULT_WORK_DIR)
    outputJsonPath = _resolveOptionalPath(outputJson)
    outputMdPath = _resolveOptionalPath(outputMd)
    workPath.mkdir(parents=True, exist_ok=True)
    artifactsDir = workPath / "artifacts"

    r1Path = evalPath / "demo_r1.json" if (evalPath / "demo_r1.json").is_file() else evalPath / "r1EvalSnapshot.json"
    r2Path = evalPath / "demo_r2.json" if (evalPath / "demo_r2.json").is_file() else evalPath / "r2EvalSnapshot.json"
    qPath = evalPath / "demo_queries.json" if (evalPath / "demo_queries.json").is_file() else evalPath / "evalQueries.json"
    r1Records = _readJsonArray(r1Path)
    r2Records = _readJsonArray(r2Path)
    queryRecords = _readJsonArray(qPath)
    if not r1Records or not r2Records or not queryRecords:
        raise ValueError("evaluation snapshots and query set must all be non-empty")

    cfg = _makeConfig(runMode, chatModel=chatModel)
    embedFn = _makeEmbedFn(runMode, cfg, embedDim=embedDim)
    chatFn = _makeChatFn(runMode, cfg) if withLlm else None
    snapshotVersion = (
        f"eval_{runMode}_{todayKst.strftime('%Y%m%d')}_{uuid.uuid4().hex[:6]}"
    )

    perQuery: dict[str, dict[str, Any]] = {}
    conn = openConnection(workPath / "eval.db")
    try:
        initDatabase(conn)
        refreshSummary = runR2RefreshCycle(
            conn=conn,
            cfg=cfg,
            rawRecords=r2Records,
            r1Records=r1Records,
            artifactsDir=artifactsDir,
            snapshotVersion=snapshotVersion,
            todayKst=todayKst,
            embedFn=embedFn,
            midCfg=midCfg,
        )
        midlandArtifactPath = Path(refreshSummary["midland"]["artifactPath"])
        loaded = loadActiveMidLandSnapshot(
            conn,
            midlandArtifactPath,
            expectedModel=cfg.embeddingModel,
        )

        for queryIndex, queryRecord in enumerate(queryRecords, start=1):
            queryText = str(queryRecord.get("query") or "").strip()
            if not queryText:
                raise ValueError(f"query at index {queryIndex} is empty")
            queryId = str(queryRecord.get("query_id") or f"Q_{queryIndex:03d}")
            if queryId in perQuery:
                raise ValueError(f"duplicate query_id: {queryId}")

            stageAHits = checkStageAInputGuardrail(queryText)
            stageAFlags = [f"STAGE_A:{label}" for label in stageAHits]
            slots = _querySlots(queryRecord, useGoldSlots)
            queryVec: np.ndarray | None = None
            if not stageAHits:
                queryMatrix = np.asarray(embedFn([queryText]), dtype=np.float32)
                if queryMatrix.ndim != 2 or queryMatrix.shape[0] != 1:
                    raise ValueError(
                        f"embedFn must return shape (1, D), got {queryMatrix.shape}"
                    )
                queryVec = queryMatrix[0]

            goldIds = _readStringListField(queryRecord, "gold_r2_ids")
            category = str(queryRecord.get("category") or "")
            queryResult: dict[str, Any] = {
                "queryId": queryId,
                "query": queryText,
                "category": category,
                "expectedRoute": str(queryRecord.get("expected_route") or ""),
                "expectedProductLine": queryRecord.get("expected_product_line"),
                "goldR2Ids": goldIds,
                "forbiddenPatterns": _readStringListField(
                    queryRecord, "forbidden_patterns"
                ),
                "isAdversarial": category.startswith("adversarial")
                or queryId.upper().startswith("Q_ADV"),
                "slots": dataclasses.asdict(slots),
                "stageAGuardrailFlags": stageAFlags,
                "modes": {},
            }
            offset = (queryIndex - 1) % len(RETRIEVAL_MODES)
            for retrievalMode in (
                RETRIEVAL_MODES[offset:] + RETRIEVAL_MODES[:offset]
            ):
                queryResult["modes"][retrievalMode] = _runRetrievalMode(
                    conn=conn,
                    loaded=loaded,
                    queryText=queryText,
                    queryVec=queryVec,
                    todayKst=todayKst,
                    retrievalMode=retrievalMode,
                    slots=slots,
                    topK=topK,
                    midCfg=midCfg,
                )

            if withLlm:
                if chatFn is None:
                    raise RuntimeError("chatFn was not initialized")
                llmResult = routeAndRespond(
                    conn=conn,
                    loaded=loaded,
                    queryText=queryText,
                    embedFn=embedFn,
                    chatFn=chatFn,
                    todayKst=todayKst,
                    retrievalMode="midland",
                    evalMode=False,
                    cfg=midCfg,
                    slotsOverride=slots,
                    topK=topK,
                )
                llmResult["matchedR2Ids"] = [
                    str(grant.get("r2_id"))
                    for grant in llmResult.get("matchedGrants", [])
                    if grant.get("r2_id") is not None
                ]
                llmResult["matchedR1Ids"] = [
                    str(item.get("r1_id"))
                    for item in llmResult.get("matchedR1", [])
                    if item.get("r1_id") is not None
                ]
                queryResult["llm"] = llmResult
            perQuery[queryId] = queryResult
    finally:
        conn.close()

    modeMetrics = {
        retrievalMode: _computeModeMetrics(perQuery, retrievalMode, topK)
        for retrievalMode in RETRIEVAL_MODES
    }
    summary: dict[str, Any] = {
        "mode": runMode,
        "todayKst": todayKst.isoformat(),
        "evalDir": str(evalPath),
        "workDir": str(workPath),
        "snapshotVersion": snapshotVersion,
        "embeddingModel": cfg.embeddingModel,
        "embedDim": embedDim,
        "chatModel": cfg.chatModel,
        "queryCount": len(queryRecords),
        "topK": topK,
        "useGoldSlots": bool(useGoldSlots),
        "withLlm": bool(withLlm),
        "midlandConfig": dataclasses.asdict(midCfg),
        "refresh": refreshSummary,
        "modes": modeMetrics,
        "llm": None,
        "perQuery": perQuery,
    }
    if withLlm:
        llmSummary = _buildLlmSummary(perQuery)
        summary["llm"] = llmSummary
        summary["llmCalls"] = llmSummary["llmCalls"]
        summary["fallbackCount"] = llmSummary["fallbackCount"]
        summary["llmGuardrailPassRate"] = llmSummary["llmGuardrailPassRate"]
        summary["llmLatencyMs"] = llmSummary["llmLatencyMs"]

    if outputJsonPath is not None:
        _writeJson(outputJsonPath, summary)
    if outputMdPath is not None:
        _writeMarkdown(outputMdPath, summary)
    return summary


def _buildArgumentParser() -> argparse.ArgumentParser:
    defaults = MidLandConfig()
    parser = argparse.ArgumentParser(
        description="Run the 28-query, 5-way intraRag ablation benchmark."
    )
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--today", default=DEFAULT_TODAY_KST.isoformat())
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--with-llm", action="store_true", dest="withLlm")
    parser.add_argument(
        "--use-gold-slots",
        action="store_true",
        dest="useGoldSlots",
    )
    parser.add_argument("--output-json", type=Path, default=None, dest="outputJson")
    parser.add_argument("--output-md", type=Path, default=None, dest="outputMd")
    parser.add_argument("--steps-t", type=int, default=defaults.stepsT, dest="stepsT")
    parser.add_argument("--lam", type=float, default=defaults.lam)
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument(
        "--theta-noise",
        type=float,
        default=defaults.thetaNoise,
        dest="thetaNoise",
    )
    parser.add_argument(
        "--theta-r1",
        type=float,
        default=defaults.thetaR1,
        dest="thetaR1",
    )
    parser.add_argument(
        "--theta-cross",
        type=float,
        default=defaults.thetaCross,
        dest="thetaCross",
    )
    parser.add_argument(
        "--theta-s2",
        type=float,
        default=defaults.thetaS2,
        dest="thetaS2",
    )
    parser.add_argument("--k1", type=int, default=defaults.k1)
    parser.add_argument("--top-k", type=int, default=3, dest="topK")
    parser.add_argument("--embed-dim", type=int, default=None, dest="embedDim")
    parser.add_argument("--chat-model", type=str, default=None, dest="chatModel")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the offline/live 5-way benchmark."""
    parser = _buildArgumentParser()
    args = parser.parse_args(argv)
    try:
        todayKst = datetime.date.fromisoformat(args.today)
    except ValueError:
        parser.error(f"--today must be YYYY-MM-DD, got {args.today!r}")

    midCfg = MidLandConfig(
        stepsT=args.stepsT,
        lam=args.lam,
        alpha=args.alpha,
        thetaNoise=args.thetaNoise,
        thetaR1=args.thetaR1,
        thetaCross=args.thetaCross,
        thetaS2=args.thetaS2,
        k1=args.k1,
    )
    summary = runBenchmark(
        mode=args.mode,
        todayKst=todayKst,
        evalDir=args.eval_dir,
        workDir=args.work_dir,
        withLlm=args.withLlm,
        useGoldSlots=args.useGoldSlots,
        topK=args.topK,
        embedDim=args.embedDim,
        chatModel=args.chatModel,
        midCfg=midCfg,
        outputJson=args.outputJson,
        outputMd=args.outputMd,
    )

    topK = int(summary["topK"])
    print(
        f"intraRag benchmark | mode={summary['mode']} | "
        f"queries={summary['queryCount']} | snapshot={summary['snapshotVersion']}"
    )
    print(
        f"mode         recall@{topK}  hit@{topK}     mrr       routeAcc  "
        "oodP      oodR      guard     meanMs    p95Ms"
    )
    for retrievalMode in RETRIEVAL_MODES:
        metrics = summary["modes"][retrievalMode]
        latency = metrics["latencyMs"]
        print(
            f"{retrievalMode:<12} "
            f"{metrics['recallAtK']:.4f}    "
            f"{metrics['hitAtK']:.4f}    "
            f"{metrics['mrr']:.4f}    "
            f"{metrics['routeAccuracy']:.4f}    "
            f"{metrics['oodPrecision']:.4f}    "
            f"{metrics['oodRecall']:.4f}    "
            f"{metrics['guardrailPassRate']:.4f}    "
            f"{latency['mean']:.3f}    "
            f"{latency['p95']:.3f}"
        )
    if summary.get("llm") is not None:
        llm = summary["llm"]
        print(
            f"LLM calls={llm['llmCalls']} fallbacks={llm['fallbackCount']} "
            f"guardrailPass={llm['llmGuardrailPassRate']:.4f} "
            f"meanMs={llm['llmLatencyMs']['mean']:.3f}"
        )
    if args.outputJson is not None:
        print(f"JSON report: {args.outputJson}")
    if args.outputMd is not None:
        print(f"Markdown report: {args.outputMd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())