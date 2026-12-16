"""OpenAI-format (/v1/chat/completions) HTTP API server and Cron refresh runner (WBS 3.4)."""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

from intraRag.catalogBridgeStore import openConnection, pruneExpiredCache, upsertR1Catalog
from intraRag.config import AppConfig, loadConfig
from intraRag.dimensionalMapper import (
    OpenAICompatEmbeddingClient,
    buildR2CenteredArtifact,
    buildStaticR1Artifact,
)
from intraRag.govApiFetcher import ingestR2Snapshot, kstToday
from intraRag.leadChatRouter import (
    ChatFn,
    EmbedFn,
    OpenAICompatChatClient,
    checkStageAInputGuardrail,
    routeAndRespond,
)
from intraRag.middleSpaceEngine import (
    LoadedMidLand,
    MidLandConfig,
    VALID_RETRIEVAL_MODES,
    buildAndSaveMidLandSnapshot,
    loadActiveMidLandSnapshot,
    retrieveDoggo,
)

KST_TZ = ZoneInfo("Asia/Seoul")


@dataclass
class AppServerState:
    """Thread-safe container for runtime config, loaded MidLand snapshot, and clients."""

    config: AppConfig
    dbPath: Path
    midlandArtifactPath: Path
    embedFn: EmbedFn
    chatFn: ChatFn
    midlandConfig: MidLandConfig = MidLandConfig()
    debugToken: str | None = None
    todayFn: Callable[[], datetime.date] = kstToday
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _cachedLoaded: LoadedMidLand | None = None

    def getLoadedMidLand(self, conn: sqlite3.Connection) -> LoadedMidLand:
        """Load active MidLand artifact cleanly if uncached or version/hash changed."""
        activeRow = conn.execute(
            "SELECT snapshot_version, npz_sha256 FROM snapshot_manifest WHERE is_active = 1;"
        ).fetchone()
        if activeRow is None:
            raise RuntimeError("No active snapshot_manifest row available")
        activeVer = str(activeRow["snapshot_version"])
        activeSha = str(activeRow["npz_sha256"])

        with self._lock:
            if (
                self._cachedLoaded is not None
                and self._cachedLoaded.snapshotVersion == activeVer
                and self._cachedLoaded.npzSha256 == activeSha
            ):
                return self._cachedLoaded
            loaded = loadActiveMidLandSnapshot(
                conn, self.midlandArtifactPath, expectedModel=self.config.embeddingModel
            )
            self._cachedLoaded = loaded
            return loaded


def _extractUserQueryFromMessages(messages: Any) -> str:
    """Extract latest user turn text from an OpenAI messages payload."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")

    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(part.get("text") or "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            joined = " ".join(parts).strip()
            if joined:
                return joined

    raise ValueError("'messages' must contain at least one non-empty user message")


def handleHealth(state: AppServerState) -> tuple[int, dict[str, Any]]:
    """Return service health and active snapshot metadata without exposing secrets."""
    conn = openConnection(state.dbPath)
    try:
        row = conn.execute(
            "SELECT snapshot_version FROM snapshot_manifest WHERE is_active = 1;"
        ).fetchone()
        activeVersion = str(row["snapshot_version"]) if row is not None else None
    finally:
        conn.close()
    return 200, {
        "status": "ok",
        "snapshot_version": activeVersion,
        "eval_mode": state.config.evalMode,
        "embedding_model": state.config.embeddingModel,
        "chat_model": state.config.chatModel,
    }


def handleDebugRetrieve(
    state: AppServerState,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Handle local/admin-only POST /debug/retrieve for 5-way ablation inspection."""
    if state.debugToken:
        normHeaders = {k.lower(): v for k, v in (headers or {}).items()}
        provided = normHeaders.get("x-debug-token", "")
        if provided != state.debugToken:
            return 403, {"error": {"message": "Forbidden: invalid X-Debug-Token", "type": "auth_error"}}

    if not isinstance(payload, dict):
        return 400, {"error": {"message": "JSON object body required", "type": "invalid_request_error"}}

    queryText = payload.get("query")
    if not isinstance(queryText, str) or not queryText.strip():
        return 400, {"error": {"message": "'query' must be a non-empty string", "type": "invalid_request_error"}}

    retrievalMode = str(payload.get("retrieval_mode") or "midland").strip()
    if retrievalMode not in VALID_RETRIEVAL_MODES:
        return 400, {
            "error": {
                "message": f"Invalid 'retrieval_mode': {retrievalMode!r}; allowed={sorted(VALID_RETRIEVAL_MODES)}",
                "type": "invalid_request_error",
            }
        }

    topKRaw = payload.get("top_k", 3)
    try:
        topK = max(1, min(20, int(topKRaw)))
    except (TypeError, ValueError):
        return 400, {"error": {"message": "'top_k' must be an integer", "type": "invalid_request_error"}}

    productLine = payload.get("product_line")
    regionFilter = payload.get("region_filter")
    hasGrantIntent = bool(payload.get("has_grant_intent", True))

    conn = openConnection(state.dbPath)
    try:
        loaded = state.getLoadedMidLand(conn)
        qVec = state.embedFn([queryText.strip()])[0]
        res = retrieveDoggo(
            conn=conn,
            loaded=loaded,
            queryText=queryText.strip(),
            queryVec=qVec,
            todayKst=state.todayFn(),
            retrievalMode=retrievalMode,
            productLine=productLine,
            regionFilter=regionFilter,
            hasGrantIntent=hasGrantIntent,
            topK=topK,
            cfg=state.midlandConfig,
        )
    finally:
        conn.close()

    return 200, {
        "route": res["route"],
        "retrievalMode": res["retrievalMode"],
        "snapshotVersion": res["snapshotVersion"],
        "matchedGrants": res["matchedGrants"],
        "matchedR1": res["matchedR1"],
        "scores": res["scores"],
        "validGrantCount": res["validGrantCount"],
        "guardrailFlags": [f"STAGE_A:{flag}" for flag in checkStageAInputGuardrail(queryText)],
    }


def handleChatCompletions(
    state: AppServerState,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Handle POST /v1/chat/completions returning strictly pure OpenAI-compatible JSON."""
    if not isinstance(payload, dict):
        return 400, {"error": {"message": "JSON object body required", "type": "invalid_request_error"}}

    try:
        queryText = _extractUserQueryFromMessages(payload.get("messages"))
    except ValueError as exc:
        return 400, {"error": {"message": str(exc), "type": "invalid_request_error"}}

    reqModel = str(payload.get("model") or state.config.chatModel)

    conn = openConnection(state.dbPath)
    try:
        loaded = state.getLoadedMidLand(conn)
        res = routeAndRespond(
            conn=conn,
            loaded=loaded,
            queryText=queryText,
            embedFn=state.embedFn,
            chatFn=state.chatFn,
            todayKst=state.todayFn(),
            retrievalMode="midland",
            evalMode=state.config.evalMode,
            cfg=state.midlandConfig,
        )
    finally:
        conn.close()

    # Pure OpenAI-compatible top-level schema only (Locked Candidate 2).
    return 200, {
        "id": f"chatcmpl-intrarag-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": reqModel,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": res["answer"],
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def createRequestHandlerClass(state: AppServerState) -> type[BaseHTTPRequestHandler]:
    """Bind AppServerState to a BaseHTTPRequestHandler subclass cleanly."""

    class _IntraRagHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Suppress raw request logging in Zero-User-Data mode.
            if state.config.evalMode:
                super().log_message(format, *args)

        def _sendJson(self, statusCode: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(statusCode)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _readJsonBody(self) -> dict[str, Any] | None:
            try:
                contentLen = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if contentLen <= 0 or contentLen > 1_048_576:
                return None
            raw = self.rfile.read(contentLen)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception:
                return None
            return parsed if isinstance(parsed, dict) else None

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] == "/health":
                code, body = handleHealth(state)
                self._sendJson(code, body)
                return
            self._sendJson(404, {"error": {"message": "Not Found", "type": "not_found"}})

        def do_POST(self) -> None:  # noqa: N802
            routePath = self.path.split("?", 1)[0]
            payload = self._readJsonBody()
            if payload is None:
                self._sendJson(
                    400,
                    {"error": {"message": "Valid JSON object body required", "type": "invalid_request_error"}},
                )
                return

            try:
                if routePath == "/v1/chat/completions":
                    code, body = handleChatCompletions(state, payload)
                    self._sendJson(code, body)
                    return

                if routePath == "/debug/retrieve":
                    hdrs = {k: v for k, v in self.headers.items()}
                    code, body = handleDebugRetrieve(state, payload, headers=hdrs)
                    self._sendJson(code, body)
                    return
            except RuntimeError:
                self._sendJson(
                    502,
                    {"error": {"message": "Upstream service error", "type": "upstream_error"}},
                )
                return
            except Exception:
                self._sendJson(
                    500,
                    {"error": {"message": "Internal server error", "type": "internal_error"}},
                )
                return

            self._sendJson(404, {"error": {"message": "Not Found", "type": "not_found"}})

    return _IntraRagHandler


def createHttpServer(
    state: AppServerState,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a multi-threaded stdlib HTTP server bound by default to localhost."""
    handlerCls = createRequestHandlerClass(state)
    return ThreadingHTTPServer((host, port), handlerCls)


def runR2RefreshCycle(
    conn: sqlite3.Connection,
    cfg: AppConfig,
    rawRecords: Sequence[dict[str, Any]],
    r1Records: Sequence[dict[str, Any]],
    artifactsDir: Path,
    snapshotVersion: str,
    todayKst: datetime.date,
    embedFn: EmbedFn,
    midCfg: MidLandConfig = MidLandConfig(),
    sourceApi: str = "bizinfo",
    ttlDays: int = 45,
) -> dict[str, Any]:
    """Cron entrypoint (0 9,17 * * *): full ingest -> DF -> embed cache -> MidLand atomic swap -> prune."""
    artifactsDir.mkdir(parents=True, exist_ok=True)
    r1Npz = artifactsDir / "r1_static.npz"
    r2Npz = artifactsDir / f"r2_{snapshotVersion}.npz"
    midNpz = artifactsDir / f"midland_{snapshotVersion}.npz"

    r1Sync = upsertR1Catalog(conn, list(r1Records))
    r1Art = buildStaticR1Artifact(conn, r1Records, r1Npz, cfg.embeddingModel, embedFn)
    ingestRes = ingestR2Snapshot(
        conn=conn,
        rawRecords=list(rawRecords),
        todayKst=todayKst,
        snapshotVersion=snapshotVersion,
        sourceApi=sourceApi,
        embeddingModel=cfg.embeddingModel,
        r1ContentHash=str(r1Art["r1ContentHash"]),
    )
    r2Art = buildR2CenteredArtifact(
        conn, snapshotVersion, r2Npz, cfg.embeddingModel, embedFn
    )
    midRes = buildAndSaveMidLandSnapshot(
        conn=conn,
        snapshotVersion=snapshotVersion,
        r1ArtifactPath=r1Npz,
        r2ArtifactPath=r2Npz,
        midlandArtifactPath=midNpz,
        cfg=midCfg,
        expectedModel=cfg.embeddingModel,
    )
    prunedCount = pruneExpiredCache(conn, ttlDays=ttlDays)

    return {
        "snapshotVersion": snapshotVersion,
        "r1Sync": r1Sync,
        "ingest": {
            "passedCount": ingestRes["passedCount"],
            "failedCount": ingestRes["failedCount"],
        },
        "r2Quarantined": r2Art["quarantinedIds"],
        "midland": midRes,
        "cachePruned": prunedCount,
    }


def buildDefaultServerState(
    repoRootOverride: Path | None = None,
    debugToken: str | None = None,
) -> AppServerState:
    """Construct AppServerState using AppConfig and live OpenAI-compatible HTTP clients."""
    cfg = loadConfig(repoRootOverride=repoRootOverride)
    embedClient = OpenAICompatEmbeddingClient(
        apiKey=cfg.aiEmbeddingApiKey,
        endpointUrl=cfg.aiEmbeddingUrl,
        modelName=cfg.embeddingModel,
        expectedDim=cfg.embeddingDim,
    )
    chatClient = OpenAICompatChatClient(
        apiKey=cfg.aiChatApiKey,
        endpointUrl=cfg.aiChatUrl,
        modelName=cfg.chatModel,
        maxTokens=4096,
        reasoningEffort=cfg.reasoningEffort,
    )
    conn = openConnection(cfg.sqliteDbPath)
    try:
        row = conn.execute(
            "SELECT snapshot_version FROM snapshot_manifest WHERE is_active = 1;"
        ).fetchone()
        if row is None:
            raise RuntimeError(
                "No active snapshot_manifest found; run 'grail init --from-examples --offline' "
                "or refresh ingestion first"
            )
        activeVer = str(row["snapshot_version"])
    finally:
        conn.close()

    return AppServerState(
        config=cfg,
        dbPath=cfg.sqliteDbPath,
        midlandArtifactPath=cfg.dataArtifactsDir / f"midland_{activeVer}.npz",
        embedFn=embedClient,
        chatFn=chatClient,
        debugToken=debugToken,
    )
