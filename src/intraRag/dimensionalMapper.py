"""DB-wise mean centering, L2 normalization, embedding cache client, and vector artifacts (WBS 3.2)."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sqlite3
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from intraRag.catalogBridgeStore import (
    computeCanonicalHash,
    getCachedEmbedding,
    putCachedEmbedding,
)

R1_FIELD_WEIGHTS: dict[str, float] = {
    "title": 0.40,
    "specs_text": 0.35,
    "admin_bridge_tags": 0.25,
}
R2_FIELD_WEIGHTS: dict[str, float] = {
    "title": 0.40,
    "support_text": 0.35,
    "target_text": 0.25,
}
MIN_VECTOR_NORM: float = 1e-6

_RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504, 529})

EmbedFn = Callable[[Sequence[str]], np.ndarray]


def _resolveEmbeddingsUrl(endpointUrl: str) -> str:
    """Normalize either a base /v1 URL or a full /v1/embeddings endpoint URL."""
    base = endpointUrl.strip().rstrip("/")
    if not base:
        raise ValueError("endpointUrl must not be empty")
    if base.endswith("/embeddings"):
        return base
    if base.endswith("/v1"):
        return f"{base}/embeddings"
    return f"{base}/v1/embeddings"


def _fileSha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OpenAICompatEmbeddingClient:
    """Batch HTTP client for OpenAI-compatible embedding endpoints (e.g. comsat-embed-ko-8b)."""

    def __init__(
        self,
        apiKey: str,
        endpointUrl: str,
        modelName: str,
        batchSize: int = 16,
        maxRetries: int = 3,
        timeout: float = 30.0,
        backoffBase: float = 0.5,
        expectedDim: int | None = None,
        opener: Callable[..., Any] | None = None,
        sleepFn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._apiKey = apiKey.strip()
        if not self._apiKey:
            raise ValueError("apiKey must not be empty")
        self.requestUrl = _resolveEmbeddingsUrl(endpointUrl)
        self.modelName = modelName.strip()
        if not self.modelName:
            raise ValueError("modelName must not be empty")
        if batchSize < 1:
            raise ValueError("batchSize must be >= 1")
        if maxRetries < 0:
            raise ValueError("maxRetries must be >= 0")
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        self.batchSize = int(batchSize)
        self.maxRetries = int(maxRetries)
        self.timeout = float(timeout)
        self.backoffBase = float(backoffBase)
        self.expectedDim = expectedDim
        self._opener = opener or urllib.request.urlopen
        self._sleepFn = sleepFn

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a sequence of non-empty strings into a float32 matrix."""
        return self.embedTexts(texts)

    def embedTexts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed input texts in bounded batches with retry and dimension checks."""
        if not texts:
            raise ValueError("Input texts must not be empty")
        cleaned: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Text at index {idx} must be a non-empty string")
            cleaned.append(text)

        batches: list[np.ndarray] = []
        inferredDim = self.expectedDim
        for start in range(0, len(cleaned), self.batchSize):
            chunk = cleaned[start : start + self.batchSize]
            arr = self._embedBatchWithRetry(chunk)
            if inferredDim is None:
                inferredDim = int(arr.shape[1])
            elif int(arr.shape[1]) != inferredDim:
                raise RuntimeError(
                    f"Embedding dimension mismatch: expected {inferredDim}, got {arr.shape[1]}"
                )
            batches.append(arr)

        if len(batches) == 1:
            return batches[0]
        return np.vstack(batches).astype(np.float32, copy=False)

    def _sanitizeErrorText(self, rawText: str) -> str:
        """Remove any accidental API key echo from response error snippets."""
        snippet = rawText.strip().replace("\r", " ").replace("\n", " ")[:200]
        if self._apiKey and self._apiKey in snippet:
            snippet = snippet.replace(self._apiKey, "[REDACTED]")
        return snippet

    def _embedBatchWithRetry(self, batch: list[str]) -> np.ndarray:
        """POST one batch with exponential backoff on transient failures."""
        payload = json.dumps({"model": self.modelName, "input": batch}).encode("utf-8")

        for attempt in range(self.maxRetries + 1):
            req = urllib.request.Request(
                self.requestUrl,
                data=payload,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self._apiKey}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "intraRag-embed-client/0.1",
                },
            )
            try:
                with self._opener(req, timeout=self.timeout) as resp:
                    rawBody = resp.read()
                return self._parseBatchResponse(rawBody, len(batch))
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                errBody = ""
                try:
                    errBody = self._sanitizeErrorText(exc.read(512).decode("utf-8", errors="replace"))
                except Exception:
                    errBody = ""
                if status in _RETRYABLE_HTTP_STATUS and attempt < self.maxRetries:
                    self._sleepFn(self.backoffBase * (2**attempt))
                    continue
                raise RuntimeError(
                    f"Embedding API HTTP {status} from {self.requestUrl}: {errBody or 'no body'}"
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < self.maxRetries:
                    self._sleepFn(self.backoffBase * (2**attempt))
                    continue
                raise RuntimeError(
                    f"Embedding API transport failure ({type(exc).__name__}) after "
                    f"{self.maxRetries + 1} attempts"
                ) from None

        raise RuntimeError("Embedding API retry loop exhausted unexpectedly")

    def _parseBatchResponse(self, rawBody: bytes, expectedCount: int) -> np.ndarray:
        """Validate OpenAI-format embedding JSON payload into finite float32 (N, D)."""
        try:
            doc = json.loads(rawBody.decode("utf-8"))
        except Exception:
            raise RuntimeError("Embedding API returned invalid JSON payload") from None

        items = doc.get("data") if isinstance(doc, dict) else None
        if not isinstance(items, list) or len(items) != expectedCount:
            got = len(items) if isinstance(items, list) else type(items).__name__
            raise RuntimeError(
                f"Embedding API returned unexpected item count: expected {expectedCount}, got {got}"
            )

        ordered = sorted(
            enumerate(items),
            key=lambda pair: int(pair[1].get("index", pair[0])) if isinstance(pair[1], dict) else pair[0],
        )
        vectors: list[Any] = []
        for _, item in ordered:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise RuntimeError("Embedding API item missing numeric 'embedding' list")
            vectors.append(item["embedding"])

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != expectedCount or arr.shape[1] == 0:
            raise RuntimeError(f"Embedding API returned invalid matrix shape: {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise RuntimeError("Embedding API returned NaN or Inf values")
        return arr


def computeFieldHash(cleanedText: str) -> str:
    """Compute SHA-256 hex key for a normalized text field."""
    return hashlib.sha256(cleanedText.encode("utf-8")).hexdigest()


def embedTextsWithCache(
    conn: sqlite3.Connection,
    modelName: str,
    texts: Sequence[str],
    embedFn: EmbedFn,
    nowUtc: datetime.datetime | None = None,
) -> np.ndarray:
    """Embed texts using SQLite embedding_cache and deduplicate in-batch cache misses."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    uniqueTexts: list[str] = []
    uniqueIndexByText: dict[str, int] = {}
    textToUniqueIdx: list[int] = []
    for rawText in texts:
        if not isinstance(rawText, str) or not rawText.strip():
            raise ValueError("Cannot embed empty or whitespace-only text")
        idx = uniqueIndexByText.get(rawText)
        if idx is None:
            idx = len(uniqueTexts)
            uniqueIndexByText[rawText] = idx
            uniqueTexts.append(rawText)
        textToUniqueIdx.append(idx)

    uniqueVectors: list[np.ndarray | None] = [None] * len(uniqueTexts)
    missIndices: list[int] = []
    missTexts: list[str] = []
    missHashes: list[str] = []
    inferredDim: int | None = None

    for uIdx, text in enumerate(uniqueTexts):
        fieldHash = computeFieldHash(text)
        cached = getCachedEmbedding(conn, modelName, fieldHash, nowUtc=nowUtc)
        if cached is not None:
            if inferredDim is None:
                inferredDim = int(cached.shape[0])
            elif int(cached.shape[0]) != inferredDim:
                raise ValueError(
                    f"Cached embedding dim mismatch for hash {fieldHash}: "
                    f"expected {inferredDim}, got {cached.shape[0]}"
                )
            uniqueVectors[uIdx] = cached
        else:
            missIndices.append(uIdx)
            missTexts.append(text)
            missHashes.append(fieldHash)

    if missTexts:
        embedded = np.asarray(embedFn(missTexts), dtype=np.float32)
        if embedded.ndim != 2 or embedded.shape[0] != len(missTexts) or embedded.shape[1] == 0:
            raise ValueError(
                f"embedFn returned invalid shape {embedded.shape} for {len(missTexts)} texts"
            )
        if not np.all(np.isfinite(embedded)):
            raise ValueError("embedFn returned NaN or Inf values")
        if inferredDim is not None and int(embedded.shape[1]) != inferredDim:
            raise ValueError(
                f"embedFn dimension {embedded.shape[1]} does not match cached dim {inferredDim}"
            )
        for rowIdx, (uIdx, fieldHash) in enumerate(zip(missIndices, missHashes)):
            vec = embedded[rowIdx].astype(np.float32, copy=True)
            putCachedEmbedding(conn, modelName, fieldHash, vec, nowUtc=nowUtc)
            uniqueVectors[uIdx] = vec

    orderedVectors = [uniqueVectors[uIdx] for uIdx in textToUniqueIdx]
    return np.stack(orderedVectors, axis=0).astype(np.float32, copy=False)


def computeWeightedDocVector(
    fieldVectors: dict[str, np.ndarray | None],
    weights: dict[str, float],
    minNorm: float = MIN_VECTOR_NORM,
    expectedDim: int | None = None,
) -> np.ndarray:
    """Combine field embeddings with weight re-normalization and return an L2-unit float32 vector."""
    weightedSum: np.ndarray | None = None
    activeWeight = 0.0

    for fieldName, weight in weights.items():
        if weight <= 0.0:
            continue
        rawVec = fieldVectors.get(fieldName)
        if rawVec is None:
            continue
        arr = np.asarray(rawVec, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"Field '{fieldName}' vector must be non-empty 1D, got {arr.shape}")
        if expectedDim is not None and arr.size != expectedDim:
            raise ValueError(
                f"Field '{fieldName}' vector dim {arr.size} != expectedDim {expectedDim}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Field '{fieldName}' vector contains NaN or Inf")
        norm = float(np.linalg.norm(arr.astype(np.float64)))
        if norm < minNorm:
            raise ValueError(f"Field '{fieldName}' vector norm {norm:.3e} < {minNorm:.3e}")
        unitVec = arr.astype(np.float64) / norm

        if weightedSum is None:
            weightedSum = np.zeros_like(unitVec, dtype=np.float64)
        elif unitVec.shape != weightedSum.shape:
            raise ValueError(
                f"Field '{fieldName}' vector dim {unitVec.shape} != expected {weightedSum.shape}"
            )
        weightedSum += float(weight) * unitVec
        activeWeight += float(weight)

    if weightedSum is None or activeWeight <= 0.0:
        raise ValueError("No non-empty weighted fields available to construct document vector")

    combined = weightedSum / activeWeight
    combinedNorm = float(np.linalg.norm(combined))
    if not np.isfinite(combinedNorm) or combinedNorm < minNorm:
        raise ValueError(f"Combined document vector norm {combinedNorm:.3e} < {minNorm:.3e}")
    return (combined / combinedNorm).astype(np.float32)


def meanCenterAndL2Normalize(
    matrix: np.ndarray,
    minNorm: float = MIN_VECTOR_NORM,
    allowSingleRecord: bool = False,
    chunkSize: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute domain mean mu and row-wise L2-normalized mean-centered float32 matrix using chunked float64 guards."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Matrix must be non-empty 2D, got shape {arr.shape}")
    if chunkSize < 1:
        raise ValueError("chunkSize must be >= 1")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input matrix contains NaN or Inf values")

    nRows, dim = arr.shape
    if nRows == 1 and allowSingleRecord:
        row64 = arr[0].astype(np.float64)
        norm64 = float(np.linalg.norm(row64))
        if not np.isfinite(norm64) or norm64 < minNorm:
            raise ValueError(
                f"Degenerate single-record vector (norm={norm64:.3e} < {minNorm:.3e})"
            )
        unitSingle = (row64 / norm64).astype(np.float32)[None, :]
        return unitSingle, np.zeros(dim, dtype=np.float32)

    mu64 = np.mean(arr, axis=0, dtype=np.float64)
    mu = mu64.astype(np.float32)
    unitMatrix = np.empty((nRows, dim), dtype=np.float32)

    for start in range(0, nRows, chunkSize):
        end = min(start + chunkSize, nRows)
        centered64 = arr[start:end].astype(np.float64) - mu64
        norms64 = np.linalg.norm(centered64, axis=1)
        if not np.all(np.isfinite(norms64)):
            raise ValueError("Centered vector norms contain NaN or Inf")
        badIdx = np.where(norms64 < minNorm)[0]
        if badIdx.size > 0:
            globalIdx = start + int(badIdx[0])
            raise ValueError(
                f"Degenerate centered vector at row {globalIdx} "
                f"(norm={float(norms64[badIdx[0]]):.3e} < {minNorm:.3e})"
            )
        unitMatrix[start:end] = (centered64 / norms64[:, None]).astype(np.float32)

    return unitMatrix, mu


def centerQueryVector(
    queryVec: np.ndarray,
    mu: np.ndarray,
    minNorm: float = MIN_VECTOR_NORM,
) -> np.ndarray:
    """Mean-center and L2-normalize a query vector in float64, falling back if q == mu."""
    q = np.asarray(queryVec, dtype=np.float32)
    m = np.asarray(mu, dtype=np.float32)
    if q.ndim != 1 or q.shape != m.shape or q.size == 0:
        raise ValueError(f"Shape mismatch between query {q.shape} and mean {m.shape}")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(m)):
        raise ValueError("Query or mean vector contains NaN or Inf")

    centered64 = q.astype(np.float64) - m.astype(np.float64)
    norm = float(np.linalg.norm(centered64))
    if np.isfinite(norm) and norm >= minNorm:
        return (centered64 / norm).astype(np.float32)

    q64 = q.astype(np.float64)
    rawNorm = float(np.linalg.norm(q64))
    if not np.isfinite(rawNorm) or rawNorm < minNorm:
        raise ValueError(f"Query vector norm {rawNorm:.3e} < {minNorm:.3e}")
    return (q64 / rawNorm).astype(np.float32)


def clampedCosineMatrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute dot-product cosine similarity matrix clamped strictly to [-1.0, 1.0]."""
    matA = np.asarray(a, dtype=np.float32)
    matB = np.asarray(b, dtype=np.float32)
    if matA.ndim != 2 or matB.ndim != 2 or matA.shape[1] != matB.shape[1]:
        raise ValueError(f"Incompatible shapes for cosine matrix: {matA.shape} vs {matB.shape}")
    if not np.all(np.isfinite(matA)) or not np.all(np.isfinite(matB)):
        raise ValueError("Cosine matrix inputs contain NaN or Inf")
    sims = matA @ matB.T
    return np.clip(sims, -1.0, 1.0).astype(np.float32)


def _saveNpzAtomic(artifactPath: Path, **arrays: Any) -> str:
    """Write an uncompressed .npz archive crash-consistently and return its SHA-256."""
    artifactPath.parent.mkdir(parents=True, exist_ok=True)
    tmpFd, tmpName = tempfile.mkstemp(
        dir=str(artifactPath.parent),
        prefix=f".{artifactPath.stem}.",
        suffix=".tmp.npz",
    )
    tmpPath = Path(tmpName)
    try:
        with os.fdopen(tmpFd, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmpPath, artifactPath)
    except Exception:
        if tmpPath.exists():
            tmpPath.unlink(missing_ok=True)
        raise
    return _fileSha256(artifactPath)


def _embedWeightedRecords(
    conn: sqlite3.Connection,
    records: Sequence[dict[str, Any]],
    idField: str,
    fieldWeights: dict[str, float],
    modelName: str,
    embedFn: EmbedFn,
    nowUtc: datetime.datetime | None = None,
    expectedDim: int | None = None,
    quarantineBad: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, str]]:
    """Embed non-empty weighted fields across records; optionally quarantine invalid records."""
    presentRefs: list[tuple[int, str]] = []
    textsToEmbed: list[str] = []
    quarantinedReasons: dict[str, str] = {}
    candidateIndices: list[int] = []

    for recIdx, rec in enumerate(records):
        recId = str(rec.get(idField, recIdx))
        recRefs: list[tuple[int, str]] = []
        recTexts: list[str] = []
        for fieldName in fieldWeights:
            rawVal = str(rec.get(fieldName) or "").strip()
            if rawVal:
                recRefs.append((recIdx, fieldName))
                recTexts.append(rawVal)
        if not recRefs:
            if not quarantineBad:
                raise ValueError(f"Record '{recId}' has no non-empty weighted text fields")
            quarantinedReasons[recId] = "empty_weighted_fields"
            continue
        candidateIndices.append(recIdx)
        presentRefs.extend(recRefs)
        textsToEmbed.extend(recTexts)

    if not candidateIndices:
        return np.empty((0, 0), dtype=np.float32), [], quarantinedReasons

    embeddedMatrix = embedTextsWithCache(
        conn, modelName=modelName, texts=textsToEmbed, embedFn=embedFn, nowUtc=nowUtc
    )

    perRecordFields: dict[int, dict[str, np.ndarray]] = {idx: {} for idx in candidateIndices}
    for rowIdx, (recIdx, fieldName) in enumerate(presentRefs):
        perRecordFields[recIdx][fieldName] = embeddedMatrix[rowIdx]

    validRecords: list[dict[str, Any]] = []
    docVectors: list[np.ndarray] = []
    for recIdx in candidateIndices:
        rec = records[recIdx]
        recId = str(rec.get(idField, recIdx))
        try:
            vec = computeWeightedDocVector(
                perRecordFields[recIdx], fieldWeights, expectedDim=expectedDim
            )
        except ValueError as exc:
            if not quarantineBad:
                raise
            quarantinedReasons[recId] = str(exc)
            continue
        validRecords.append(rec)
        docVectors.append(vec)

    if not docVectors:
        return np.empty((0, 0), dtype=np.float32), [], quarantinedReasons
    return np.stack(docVectors, axis=0).astype(np.float32, copy=False), validRecords, quarantinedReasons


def _tryReuseStaticR1Artifact(
    artifactPath: Path,
    expectedHash: str,
    expectedModel: str,
    expectedIds: list[str],
) -> dict[str, Any] | None:
    """Return metadata if an existing r1_static.npz matches hash, model, and IDs cleanly."""
    if not artifactPath.exists():
        return None
    try:
        with np.load(artifactPath, allow_pickle=False) as data:
            required = {"v1", "mu1", "r1_ids", "r1_content_hash", "embedding_model"}
            if not required.issubset(set(data.files)):
                return None
            savedHash = str(data["r1_content_hash"].item())
            savedModel = str(data["embedding_model"].item())
            savedIds = [str(item) for item in data["r1_ids"].tolist()]
            v1 = data["v1"]
            mu1 = data["mu1"]
            if savedHash != expectedHash or savedModel != expectedModel or savedIds != expectedIds:
                return None
            if (
                v1.ndim != 2
                or mu1.ndim != 1
                or v1.shape[0] != len(expectedIds)
                or v1.shape[1] != mu1.shape[0]
                or not np.all(np.isfinite(v1))
                or not np.all(np.isfinite(mu1))
            ):
                return None
            dim = int(v1.shape[1])
    except Exception:
        return None

    return {
        "reused": True,
        "count": len(expectedIds),
        "dim": dim,
        "r1ContentHash": expectedHash,
        "artifactPath": str(artifactPath),
        "npzSha256": _fileSha256(artifactPath),
    }


def buildStaticR1Artifact(
    conn: sqlite3.Connection,
    r1Records: Sequence[dict[str, Any]],
    artifactPath: Path,
    modelName: str,
    embedFn: EmbedFn,
    nowUtc: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Build or reuse Static R'_1 mean-centered vector artifact (r1_static.npz)."""
    if not r1Records:
        raise ValueError("r1Records must not be empty")

    orderedRecords = sorted(r1Records, key=lambda rec: str(rec["r1_id"]))
    r1IdsList = [str(rec["r1_id"]) for rec in orderedRecords]
    r1Hash = computeCanonicalHash(orderedRecords)

    reused = _tryReuseStaticR1Artifact(artifactPath, r1Hash, modelName, r1IdsList)
    if reused is not None:
        return reused

    docMatrix, _, _ = _embedWeightedRecords(
        conn,
        orderedRecords,
        idField="r1_id",
        fieldWeights=R1_FIELD_WEIGHTS,
        modelName=modelName,
        embedFn=embedFn,
        nowUtc=nowUtc,
        quarantineBad=False,
    )
    v1, mu1 = meanCenterAndL2Normalize(docMatrix)
    npzSha256 = _saveNpzAtomic(
        artifactPath,
        v1=v1,
        mu1=mu1,
        r1_ids=np.asarray(r1IdsList, dtype=str),
        r1_content_hash=np.asarray(r1Hash),
        embedding_model=np.asarray(modelName),
    )
    return {
        "reused": False,
        "count": len(orderedRecords),
        "dim": int(v1.shape[1]),
        "r1ContentHash": r1Hash,
        "artifactPath": str(artifactPath),
        "npzSha256": npzSha256,
    }


def _quarantineR2Grants(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    quarantinedReasons: dict[str, str],
) -> None:
    """Demote degenerate R'_2 grants to hard_gate_passed=0 and keep FTS5 + manifest r2_count consistent."""
    if not quarantinedReasons:
        return
    with conn:
        for r2Id, reason in quarantinedReasons.items():
            row = conn.execute(
                "SELECT metadata_json FROM r2_grants WHERE snapshot_version = ? AND r2_id = ?;",
                (snapshotVersion, r2Id),
            ).fetchone()
            meta: dict[str, Any] = {}
            if row is not None and row["metadata_json"]:
                try:
                    meta = json.loads(str(row["metadata_json"]))
                except json.JSONDecodeError:
                    meta = {}
            meta["hard_gate_reason"] = f"VECTOR_QUARANTINE:{reason[:120]}"
            conn.execute(
                """
                UPDATE r2_grants
                SET hard_gate_passed = 0, metadata_json = ?
                WHERE snapshot_version = ? AND r2_id = ?;
                """,
                (json.dumps(meta, ensure_ascii=False), snapshotVersion, r2Id),
            )
            conn.execute(
                "DELETE FROM r2_grants_fts WHERE snapshot_version = ? AND r2_id = ?;",
                (snapshotVersion, r2Id),
            )
        activeCount = int(
            conn.execute(
                "SELECT COUNT(*) FROM r2_grants WHERE snapshot_version = ? AND hard_gate_passed = 1;",
                (snapshotVersion,),
            ).fetchone()[0]
        )
        conn.execute(
            "UPDATE snapshot_manifest SET r2_count = ? WHERE snapshot_version = ?;",
            (activeCount, snapshotVersion),
        )


def _centerR2WithQuarantine(
    docMatrix: np.ndarray,
    validRecords: list[dict[str, Any]],
    quarantinedReasons: dict[str, str],
    chunkSize: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Center R'_2 vectors iteratively, quarantining rows equal to domain mean instead of aborting batch."""
    curMatrix = docMatrix
    curRecords = validRecords
    while len(curRecords) > 0:
        if len(curRecords) == 1:
            v2, mu2 = meanCenterAndL2Normalize(
                curMatrix, allowSingleRecord=True, chunkSize=chunkSize
            )
            return v2, mu2, curRecords

        mu64 = np.mean(curMatrix, axis=0, dtype=np.float64)
        mu = mu64.astype(np.float32)
        nRows, dim = curMatrix.shape
        unitMatrix = np.empty((nRows, dim), dtype=np.float32)
        badPositions: list[int] = []

        for start in range(0, nRows, chunkSize):
            end = min(start + chunkSize, nRows)
            centered64 = curMatrix[start:end].astype(np.float64) - mu64
            norms64 = np.linalg.norm(centered64, axis=1)
            for localIdx, normVal in enumerate(norms64):
                pos = start + localIdx
                if not np.isfinite(normVal) or normVal < MIN_VECTOR_NORM:
                    badPositions.append(pos)
                else:
                    unitMatrix[pos] = (centered64[localIdx] / normVal).astype(np.float32)

        if not badPositions:
            return unitMatrix, mu, curRecords

        badSet = set(badPositions)
        keepIndices = [idx for idx in range(nRows) if idx not in badSet]
        for pos in badPositions:
            quarantinedReasons[str(curRecords[pos]["r2_id"])] = "degenerate_centered_norm"
        if not keepIndices:
            return np.empty((0, dim), dtype=np.float32), np.zeros(dim, dtype=np.float32), []
        curMatrix = curMatrix[keepIndices]
        curRecords = [curRecords[idx] for idx in keepIndices]

    return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.float32), []


def buildR2CenteredArtifact(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    artifactPath: Path,
    modelName: str,
    embedFn: EmbedFn,
    nowUtc: datetime.datetime | None = None,
    expectedDim: int | None = None,
) -> dict[str, Any]:
    """Build mean-centered R'_2 vector artifact ordered strictly by r2_id, quarantining bad records."""
    rows = conn.execute(
        """
        SELECT r2_id, title, support_text, target_text
        FROM r2_grants
        WHERE snapshot_version = ? AND hard_gate_passed = 1
        ORDER BY r2_id ASC;
        """,
        (snapshotVersion,),
    ).fetchall()
    if not rows:
        raise ValueError(f"No hard_gate_passed grants found for snapshot '{snapshotVersion}'")

    grantRecords = [
        {
            "r2_id": str(row["r2_id"]),
            "title": str(row["title"]),
            "support_text": str(row["support_text"]),
            "target_text": str(row["target_text"]),
        }
        for row in rows
    ]
    docMatrix, validRecords, quarantinedReasons = _embedWeightedRecords(
        conn,
        grantRecords,
        idField="r2_id",
        fieldWeights=R2_FIELD_WEIGHTS,
        modelName=modelName,
        embedFn=embedFn,
        nowUtc=nowUtc,
        expectedDim=expectedDim,
        quarantineBad=True,
    )
    if validRecords:
        v2, mu2, survivingRecords = _centerR2WithQuarantine(
            docMatrix, validRecords, quarantinedReasons
        )
    else:
        v2 = np.empty((0, 0), dtype=np.float32)
        mu2 = np.empty((0,), dtype=np.float32)
        survivingRecords = []

    _quarantineR2Grants(conn, snapshotVersion, quarantinedReasons)

    if not survivingRecords:
        raise ValueError(
            f"All grants quarantined for snapshot '{snapshotVersion}' "
            f"(quarantined={sorted(quarantinedReasons.keys())})"
        )

    r2Ids = np.asarray([rec["r2_id"] for rec in survivingRecords], dtype=str)
    npzSha256 = _saveNpzAtomic(
        artifactPath,
        v2=v2,
        mu2=mu2,
        r2_ids=r2Ids,
        snapshot_version=np.asarray(snapshotVersion),
        embedding_model=np.asarray(modelName),
    )

    with conn:
        updated = conn.execute(
            """
            UPDATE snapshot_manifest
            SET embedding_model = ?, embedding_dim = ?, npz_sha256 = ?
            WHERE snapshot_version = ?;
            """,
            (modelName, int(v2.shape[1]), npzSha256, snapshotVersion),
        ).rowcount
    if updated != 1:
        raise RuntimeError(
            f"snapshot_manifest missing row for snapshot_version='{snapshotVersion}'"
        )

    return {
        "count": len(survivingRecords),
        "dim": int(v2.shape[1]),
        "snapshotVersion": snapshotVersion,
        "artifactPath": str(artifactPath),
        "npzSha256": npzSha256,
        "quarantinedIds": sorted(quarantinedReasons.keys()),
    }
