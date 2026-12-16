"""Model C Regressive Gravity Middle Space (MidLand) and 5-mode Doggo retriever (WBS 3.3)."""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import math
import os
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from intraRag.catalogBridgeStore import activateAndBurnOldSnapshots, computeCanonicalHash
from intraRag.dimensionalMapper import (
    MIN_VECTOR_NORM,
    _fileSha256,
    _saveNpzAtomic,
    centerQueryVector,
    clampedCosineMatrix,
)
from intraRag.domainRules import loadDomainRules
from intraRag.hardFilterEngine import evaluateGrantHardGate


@dataclass(frozen=True)
class MidLandConfig:
    p: float = 2.0
    eps: float = 0.05
    wMax: float = 100.0
    lam: float = 0.30
    stepsT: int = 1
    kExplain: int = 10
    k1: int = 3
    alpha: float = 0.50
    thetaNoise: float = 0.25
    thetaR1: float = 0.35
    thetaCross: float = 0.30
    thetaS2: float = 0.24
    rrfK: int = 60
    blockSize: int = 256
    blockThresholdN2: int = 2000
    delta: float = 1e-12
    minNorm: float = MIN_VECTOR_NORM

    def __post_init__(self) -> None:
        floatFields = (
            ("p", self.p),
            ("eps", self.eps),
            ("wMax", self.wMax),
            ("lam", self.lam),
            ("alpha", self.alpha),
            ("thetaNoise", self.thetaNoise),
            ("thetaR1", self.thetaR1),
            ("thetaCross", self.thetaCross),
            ("thetaS2", self.thetaS2),
            ("delta", self.delta),
            ("minNorm", self.minNorm),
        )
        for name, val in floatFields:
            if not math.isfinite(float(val)):
                raise ValueError(f"MidLandConfig.{name} must be finite, got {val}")
        if not 0.0 <= self.thetaS2 <= 1.0:
            raise ValueError(f"MidLandConfig.thetaS2 must be in [0, 1], got {self.thetaS2}")
        if self.p < 0.0:
            raise ValueError(f"MidLandConfig.p must be >= 0, got {self.p}")
        if self.eps <= 0.0 or self.wMax <= 0.0 or self.delta <= 0.0 or self.minNorm <= 0.0:
            raise ValueError("MidLandConfig eps, wMax, delta, and minNorm must be > 0")
        if not 0.0 <= self.lam <= 1.0:
            raise ValueError(f"MidLandConfig.lam must be in [0, 1], got {self.lam}")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"MidLandConfig.alpha must be in [0, 1], got {self.alpha}")
        if self.stepsT < 1 or self.k1 < 1 or self.blockSize < 1 or self.blockThresholdN2 < 1:
            raise ValueError("MidLandConfig stepsT, k1, blockSize, and blockThresholdN2 must be >= 1")
        if self.kExplain < 0 or self.rrfK < 0:
            raise ValueError("MidLandConfig kExplain and rrfK must be >= 0")


def _validatedFiniteMatrix(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D array")
    try:
        finite = bool(np.all(np.isfinite(array)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only finite numeric values") from exc
    if not finite:
        raise ValueError(f"{name} must contain only finite values")
    return array


def computeGravityWeightsFromCosine(
    sims: np.ndarray,
    cfg: MidLandConfig = MidLandConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Convert clamped cosine similarities into raw and row-normalized gravity weights."""
    simsArray = np.asarray(sims)
    if simsArray.ndim != 2 or simsArray.size == 0:
        raise ValueError("sims must be a non-empty 2D array")
    try:
        finite = bool(np.all(np.isfinite(simsArray)))
    except (TypeError, ValueError) as exc:
        raise ValueError("sims must contain only finite numeric values") from exc
    if not finite:
        raise ValueError("sims must contain only finite values")

    d = np.clip(
        1.0 - np.clip(simsArray.astype(np.float32), -1.0, 1.0),
        0.0,
        2.0,
    )
    dPrime = np.maximum(d, cfg.eps)
    w = np.minimum(
        1.0 / (dPrime.astype(np.float64) ** cfg.p),
        cfg.wMax,
    )
    wTilde = w / (np.sum(w, axis=1, keepdims=True) + cfg.delta)
    return w.astype(np.float32), wTilde.astype(np.float32)


def computeBlockwiseCrossBlend(
    srcM: np.ndarray,
    tgtM: np.ndarray,
    cfg: MidLandConfig = MidLandConfig(),
) -> np.ndarray:
    """Blend target vectors into each source row using normalized gravity weights."""
    src = _validatedFiniteMatrix(srcM, "srcM")
    tgt = _validatedFiniteMatrix(tgtM, "tgtM")
    if src.shape[1] != tgt.shape[1]:
        raise ValueError("srcM and tgtM must have matching vector dimensions")
    if not isinstance(cfg.blockSize, (int, np.integer)) or cfg.blockSize <= 0:
        raise ValueError("cfg.blockSize must be a positive integer")

    rowCount = src.shape[0]
    tgt32 = np.asarray(tgt, dtype=np.float32)
    output = np.empty((rowCount, src.shape[1]), dtype=np.float32)

    def blendRows(start: int, end: int) -> None:
        sims = clampedCosineMatrix(src[start:end], tgt32)
        _, wTilde = computeGravityWeightsFromCosine(sims, cfg)
        # wTilde >= 0 sums to 1 per row; float32 sgemm avoids allocating an O(N2*D) float64 copy.
        output[start:end] = (wTilde @ tgt32).astype(np.float32, copy=False)

    if rowCount > cfg.blockSize or tgt.shape[0] > cfg.blockThresholdN2:
        for start in range(0, rowCount, cfg.blockSize):
            blendRows(start, min(start + cfg.blockSize, rowCount))
    else:
        blendRows(0, rowCount)

    return output


def _blendAndNormalizeChunked(
    curM: np.ndarray,
    blend: np.ndarray,
    cfg: MidLandConfig,
) -> np.ndarray:
    """Apply regressive update and float64 L2 normalization in bounded row chunks."""
    nRows, dim = curM.shape
    out = np.empty((nRows, dim), dtype=np.float32)
    step = max(1, int(cfg.blockSize))
    for start in range(0, nRows, step):
        end = min(start + step, nRows)
        zChunk = (
            (1.0 - cfg.lam) * curM[start:end].astype(np.float64)
            + cfg.lam * blend[start:end].astype(np.float64)
        )
        if not np.all(np.isfinite(zChunk)):
            raise ValueError("MidLand update produced non-finite values")
        norms = np.linalg.norm(zChunk, axis=1)
        if not np.all(np.isfinite(norms)) or np.any(norms < cfg.minNorm):
            raise ValueError("MidLand update produced an invalid row norm")
        outChunk = (zChunk / norms[:, None]).astype(np.float32)
        if not np.all(np.isfinite(outChunk)):
            raise ValueError("MidLand normalization produced non-finite values")
        out[start:end] = outChunk
    return out


def runModelCMidLand(
    v1: np.ndarray,
    v2: np.ndarray,
    cfg: MidLandConfig = MidLandConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Run the regressive cross-domain MidLand update for two vector domains."""
    v1Array = _validatedFiniteMatrix(v1, "v1")
    v2Array = _validatedFiniteMatrix(v2, "v2")
    if v1Array.shape[1] != v2Array.shape[1]:
        raise ValueError("v1 and v2 must have matching vector dimensions")
    if not isinstance(cfg.stepsT, (int, np.integer)) or cfg.stepsT < 1:
        raise ValueError("cfg.stepsT must be an integer greater than or equal to 1")
    if not 0.0 <= cfg.lam <= 1.0:
        raise ValueError("cfg.lam must satisfy 0 <= lam <= 1")

    m1 = v1Array.astype(np.float32, copy=True)
    m2 = v2Array.astype(np.float32, copy=True)

    for _ in range(cfg.stepsT):
        blend1 = computeBlockwiseCrossBlend(m1, m2, cfg)
        nextM1 = _blendAndNormalizeChunked(m1, blend1, cfg)
        del blend1

        blend2 = computeBlockwiseCrossBlend(m2, m1, cfg)
        nextM2 = _blendAndNormalizeChunked(m2, blend2, cfg)
        del blend2

        m1, m2 = nextM1, nextM2

    return m1, m2


def extractTopKExplainEdges(
    m1: np.ndarray,
    m2: np.ndarray,
    r1Ids: Sequence[str],
    r2Ids: Sequence[str],
    snapshotVersion: str,
    cfg: MidLandConfig = MidLandConfig(),
) -> list[dict[str, Any]]:
    """Extract deterministic global Top-K cross-domain explainability edges."""
    m1Array = _validatedFiniteMatrix(m1, "m1")
    m2Array = _validatedFiniteMatrix(m2, "m2")
    if m1Array.shape[1] != m2Array.shape[1]:
        raise ValueError("m1 and m2 must have matching vector dimensions")

    try:
        r1Count = len(r1Ids)
        r2Count = len(r2Ids)
    except TypeError as exc:
        raise ValueError("r1Ids and r2Ids must be sized sequences") from exc

    if r1Count != m1Array.shape[0]:
        raise ValueError("r1Ids length must match m1 rows")
    if r2Count != m2Array.shape[0]:
        raise ValueError("r2Ids length must match m2 rows")
    if m1Array.shape[0] == 0 or m2Array.shape[0] == 0:
        raise ValueError("m1 and m2 must both contain at least one row")
    if cfg.kExplain <= 0:
        return []

    n2 = m2Array.shape[0]
    localK = min(cfg.kExplain, n2)
    candidates: list[tuple[float, np.floating[Any], str, str]] = []

    for i in range(m1Array.shape[0]):
        sims = np.asarray(clampedCosineMatrix(m1Array[i : i + 1], m2Array))
        try:
            simsRow = sims.reshape(1, n2)
        except ValueError as exc:
            raise ValueError("clampedCosineMatrix returned an invalid shape") from exc

        w, wTilde = computeGravityWeightsFromCosine(simsRow, cfg)
        r1Id = r1Ids[i]

        localOrder = sorted(
            range(n2),
            key=lambda j: (
                -float(w[0, j]),
                -float(simsRow[0, j]),
                r2Ids[j],
            ),
        )[:localK]

        for j in localOrder:
            candidates.append(
                (
                    float(w[0, j]),
                    simsRow[0, j],
                    r2Ids[j],
                    r1Id,
                )
            )

    candidates.sort(
        key=lambda candidate: (
            -candidate[0],
            -float(candidate[1]),
            candidate[2],
            candidate[3],
        )
    )

    edges: list[dict[str, Any]] = []
    for rankOrder, (rawWeight, cosineSim, r2Id, r1Id) in enumerate(
        candidates[: cfg.kExplain],
        start=1,
    ):
        j = None
        edges.append(
            {
                "r1_id": r1Id,
                "r2_id": r2Id,
                "snapshot_version": snapshotVersion,
                "cosine_distance": float(1.0 - cosineSim),
                "raw_weight": float(rawWeight),
                "norm_weight": 0.0,
                "rank_order": rankOrder,
            }
        )

    # Recompute normalized weights for the selected rows without retaining all pairs.
    selectedByRow: dict[str, list[tuple[int, str]]] = {}
    for edge in edges:
        selectedByRow.setdefault(edge["r1_id"], []).append(
            (edge["rank_order"], edge["r2_id"])
        )

    rowIndexById = {r1Ids[i]: i for i in range(m1Array.shape[0])}
    for r1Id, selected in selectedByRow.items():
        i = rowIndexById[r1Id]
        sims = np.asarray(clampedCosineMatrix(m1Array[i : i + 1], m2Array))
        simsRow = sims.reshape(1, n2)
        _, wTilde = computeGravityWeightsFromCosine(simsRow, cfg)
        normByR2Id: dict[str, float] = {}
        for j in range(n2):
            normByR2Id.setdefault(r2Ids[j], float(wTilde[0, j]))
        for rankOrder, r2Id in selected:
            edges[rankOrder - 1]["norm_weight"] = normByR2Id[r2Id]

    return edges


# ---------------------------------------------------------------------------
# Unit 3.3-2 (T-19 & T-20): MidLand snapshot build, persistence, and load
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedMidLand:
    snapshotVersion: str
    embeddingModel: str
    artifactPath: Path
    npzSha256: str
    r1Ids: tuple[str, ...]
    r2Ids: tuple[str, ...]
    v1: np.ndarray
    v2: np.ndarray
    m1: np.ndarray
    m2: np.ndarray
    mu1: np.ndarray
    mu2: np.ndarray


def _loadNpzRequired(path: Path, requiredKeys: Sequence[str]) -> dict[str, np.ndarray]:
    if not path.exists():
        raise RuntimeError(f"artifact not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in requiredKeys if k not in data]
        if missing:
            raise RuntimeError(f"artifact {path} missing keys: {missing}")
        return {k: data[k] for k in data.files}


def _strItem(array: np.ndarray, name: str) -> str:
    if array.shape != ():
        raise RuntimeError(f"{name} must be a scalar array, got shape {array.shape}")
    return str(array.item())


def buildAndSaveMidLandSnapshot(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    r1ArtifactPath: Path,
    r2ArtifactPath: Path,
    midlandArtifactPath: Path,
    cfg: MidLandConfig = MidLandConfig(),
    expectedModel: str | None = None,
) -> dict[str, Any]:
    """Compute Model C MidLand matrices, persist .npz + Top-K edges, and atomically swap manifest."""
    r1Data = _loadNpzRequired(
        r1ArtifactPath, ("v1", "mu1", "r1_ids", "r1_content_hash")
    )
    r2Data = _loadNpzRequired(
        r2ArtifactPath, ("v2", "mu2", "r2_ids", "snapshot_version", "embedding_model")
    )

    r2Snapshot = _strItem(r2Data["snapshot_version"], "r2 snapshot_version")
    if r2Snapshot != snapshotVersion:
        raise RuntimeError(
            f"r2 artifact snapshot_version {r2Snapshot!r} != {snapshotVersion!r}"
        )

    r2Model = _strItem(r2Data["embedding_model"], "r2 embedding_model")
    if expectedModel is not None and r2Model != expectedModel:
        raise RuntimeError(
            f"r2 embedding_model {r2Model!r} != expected {expectedModel!r}"
        )
    if "embedding_model" in r1Data:
        r1Model = _strItem(r1Data["embedding_model"], "r1 embedding_model")
        if r1Model != r2Model:
            raise RuntimeError(
                f"r1 embedding_model {r1Model!r} != r2 embedding_model {r2Model!r}"
            )

    v1 = _validatedFiniteMatrix(np.asarray(r1Data["v1"], dtype=np.float32), "v1")
    v2 = _validatedFiniteMatrix(np.asarray(r2Data["v2"], dtype=np.float32), "v2")
    mu1 = np.asarray(r1Data["mu1"], dtype=np.float32)
    mu2 = np.asarray(r2Data["mu2"], dtype=np.float32)
    if mu1.ndim != 1 or mu2.ndim != 1 or not np.all(np.isfinite(mu1)) or not np.all(np.isfinite(mu2)):
        raise RuntimeError("mu1/mu2 must be finite 1D vectors")

    r1Ids = tuple(str(x) for x in r1Data["r1_ids"].tolist())
    r2Ids = tuple(str(x) for x in r2Data["r2_ids"].tolist())
    r1Hash = _strItem(r1Data["r1_content_hash"], "r1_content_hash")

    if len(r2Ids) == 0:
        raise RuntimeError("r2_ids is empty")

    dbR1Ids = tuple(
        str(row[0]) for row in conn.execute("SELECT r1_id FROM r1_catalog ORDER BY r1_id ASC")
    )
    if r1Ids != dbR1Ids:
        raise RuntimeError("r1_ids order does not match r1_catalog")

    dbR2Ids = tuple(
        str(row[0])
        for row in conn.execute(
            "SELECT r2_id FROM r2_grants WHERE snapshot_version = ? AND hard_gate_passed = 1 ORDER BY r2_id ASC",
            (snapshotVersion,),
        )
    )
    if r2Ids != dbR2Ids:
        raise RuntimeError("r2_ids order does not match r2_grants (hard_gate_passed = 1)")

    if v1.shape[0] != len(r1Ids):
        raise RuntimeError(f"v1 rows {v1.shape[0]} != len(r1Ids) {len(r1Ids)}")
    if v2.shape[0] != len(r2Ids):
        raise RuntimeError(f"v2 rows {v2.shape[0]} != len(r2Ids) {len(r2Ids)}")
    if v1.shape[1] != v2.shape[1] or mu1.shape[0] != v1.shape[1] or mu2.shape[0] != v2.shape[1]:
        raise RuntimeError(
            f"dimension mismatch: v1={v1.shape}, v2={v2.shape}, mu1={mu1.shape}, mu2={mu2.shape}"
        )

    m1, m2 = runModelCMidLand(v1, v2, cfg)
    edges = extractTopKExplainEdges(m1, m2, r1Ids, r2Ids, snapshotVersion, cfg)

    stagingPath = midlandArtifactPath.with_name(f".{midlandArtifactPath.stem}.staging.npz")
    backupPath = midlandArtifactPath.with_name(f".{midlandArtifactPath.stem}.bak.npz")
    npzSha256 = _saveNpzAtomic(
        stagingPath,
        v1=v1,
        v2=v2,
        m1=m1,
        m2=m2,
        mu1=mu1,
        mu2=mu2,
        r1_ids=np.asarray(r1Ids, dtype=str),
        r2_ids=np.asarray(r2Ids, dtype=str),
        snapshot_version=np.asarray(snapshotVersion),
        embedding_model=np.asarray(r2Model),
        r1_content_hash=np.asarray(r1Hash),
    )

    backupCreated = False
    swapped = False
    try:
        if midlandArtifactPath.exists():
            shutil.copy2(midlandArtifactPath, backupPath)
            backupCreated = True
        os.replace(stagingPath, midlandArtifactPath)
        swapped = True

        with conn:
            conn.execute(
                "DELETE FROM midland_edges WHERE snapshot_version = ?", (snapshotVersion,)
            )
            conn.executemany(
                "INSERT INTO midland_edges (r1_id, r2_id, snapshot_version, cosine_distance, raw_weight, norm_weight, rank_order) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        edge["r1_id"],
                        edge["r2_id"],
                        snapshotVersion,
                        float(edge["cosine_distance"]),
                        float(edge["raw_weight"]),
                        float(edge["norm_weight"]),
                        int(edge["rank_order"]),
                    )
                    for edge in edges
                ],
            )
        swapStats = activateAndBurnOldSnapshots(conn, snapshotVersion, npzSha256=npzSha256)
    except Exception:
        stagingPath.unlink(missing_ok=True)
        if swapped:
            if backupCreated and backupPath.exists():
                os.replace(backupPath, midlandArtifactPath)
            else:
                midlandArtifactPath.unlink(missing_ok=True)
        elif backupCreated:
            backupPath.unlink(missing_ok=True)
        raise
    else:
        if backupCreated:
            backupPath.unlink(missing_ok=True)

    # ONLY AFTER DB commit succeeds: remove superseded artifacts.
    if midlandArtifactPath.parent.exists():
        for artifact in midlandArtifactPath.parent.iterdir():
            if not artifact.is_file():
                continue
            if artifact == midlandArtifactPath or artifact == r1ArtifactPath:
                continue
            name = artifact.name
            if (name.startswith("midland_") and name.endswith(".npz")) or (
                name.startswith("r2_") and name.endswith(".npz")
            ):
                artifact.unlink(missing_ok=True)

    return {
        "snapshotVersion": snapshotVersion,
        "embeddingModel": r2Model,
        "r1Count": len(r1Ids),
        "r2Count": len(r2Ids),
        "dim": int(m1.shape[1]),
        "edgeCount": len(edges),
        "npzSha256": npzSha256,
        "artifactPath": str(midlandArtifactPath),
        "swapStats": swapStats,
    }


def loadActiveMidLandSnapshot(
    conn: sqlite3.Connection,
    midlandArtifactPath: Path,
    expectedModel: str | None = None,
) -> LoadedMidLand:
    """Load the active MidLand .npz snapshot and verify SHA-256, model, shape, and DB r2_id parity."""
    manifestRows = conn.execute(
        "SELECT snapshot_version, embedding_model, embedding_dim, npz_sha256 "
        "FROM snapshot_manifest WHERE is_active = 1"
    ).fetchall()
    if len(manifestRows) != 1:
        raise RuntimeError(
            f"expected exactly 1 active snapshot_manifest row, found {len(manifestRows)}"
        )
    manifest = manifestRows[0]
    manifestVersion = str(manifest["snapshot_version"])
    manifestModel = str(manifest["embedding_model"])
    manifestDim = int(manifest["embedding_dim"])
    manifestSha = str(manifest["npz_sha256"])

    if not midlandArtifactPath.exists():
        raise RuntimeError(f"midland artifact not found: {midlandArtifactPath}")
    actualSha = _fileSha256(midlandArtifactPath)
    if actualSha != manifestSha:
        raise RuntimeError(
            f"midland artifact sha256 mismatch: file {actualSha} != manifest {manifestSha}"
        )

    requiredKeys = (
        "v1",
        "v2",
        "m1",
        "m2",
        "mu1",
        "mu2",
        "r1_ids",
        "r2_ids",
        "snapshot_version",
        "embedding_model",
    )
    with np.load(midlandArtifactPath, allow_pickle=False) as data:
        missing = [k for k in requiredKeys if k not in data]
        if missing:
            raise RuntimeError(f"midland artifact missing keys: {missing}")
        v1 = np.asarray(data["v1"], dtype=np.float32)
        v2 = np.asarray(data["v2"], dtype=np.float32)
        m1 = np.asarray(data["m1"], dtype=np.float32)
        m2 = np.asarray(data["m2"], dtype=np.float32)
        mu1 = np.asarray(data["mu1"], dtype=np.float32)
        mu2 = np.asarray(data["mu2"], dtype=np.float32)
        r1Ids = tuple(str(x) for x in data["r1_ids"].tolist())
        r2Ids = tuple(str(x) for x in data["r2_ids"].tolist())
        artifactVersion = _strItem(data["snapshot_version"], "snapshot_version")
        artifactModel = _strItem(data["embedding_model"], "embedding_model")

    for name, arr in (
        ("v1", v1), ("v2", v2), ("m1", m1), ("m2", m2), ("mu1", mu1), ("mu2", mu2)
    ):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"midland artifact array {name} contains non-finite values")

    if m1.ndim != 2 or m2.ndim != 2 or v1.shape != m1.shape or v2.shape != m2.shape:
        raise RuntimeError("midland matrix shapes are inconsistent")
    if m1.shape[1] != manifestDim or m2.shape[1] != manifestDim:
        raise RuntimeError(
            f"matrix dim ({m1.shape[1]}, {m2.shape[1]}) != manifest embedding_dim {manifestDim}"
        )
    if mu1.shape != (manifestDim,) or mu2.shape != (manifestDim,):
        raise RuntimeError("mu1/mu2 shapes do not match manifest embedding_dim")
    if artifactVersion != manifestVersion:
        raise RuntimeError(
            f"artifact snapshot_version {artifactVersion!r} != manifest {manifestVersion!r}"
        )
    if artifactModel != manifestModel:
        raise RuntimeError(
            f"artifact embedding_model {artifactModel!r} != manifest {manifestModel!r}"
        )
    if expectedModel is not None and artifactModel != expectedModel:
        raise RuntimeError(
            f"artifact embedding_model {artifactModel!r} != expected {expectedModel!r}"
        )

    for name, mat in (("v1", v1), ("v2", v2), ("m1", m1), ("m2", m2)):
        for start in range(0, mat.shape[0], 256):
            rowNorms = np.linalg.norm(mat[start : start + 256].astype(np.float64), axis=1)
            if not np.all(np.abs(rowNorms - 1.0) < 1e-3):
                raise RuntimeError(f"midland artifact matrix {name} does not contain unit-norm rows")

    dbR1Ids = tuple(
        str(row[0]) for row in conn.execute("SELECT r1_id FROM r1_catalog ORDER BY r1_id ASC")
    )
    if r1Ids != dbR1Ids:
        raise RuntimeError("r1_ids order does not match live r1_catalog")

    dbR2Ids = tuple(
        str(row[0])
        for row in conn.execute(
            "SELECT r2_id FROM r2_grants WHERE snapshot_version = ? AND hard_gate_passed = 1 ORDER BY r2_id ASC",
            (manifestVersion,),
        )
    )
    if r2Ids != dbR2Ids:
        raise RuntimeError("r2_ids order does not match r2_grants (hard_gate_passed = 1)")
    if len(r1Ids) != m1.shape[0]:
        raise RuntimeError(f"len(r1Ids) {len(r1Ids)} != m1.shape[0] {m1.shape[0]}")
    if len(r2Ids) != m2.shape[0]:
        raise RuntimeError(f"len(r2Ids) {len(r2Ids)} != m2.shape[0] {m2.shape[0]}")

    return LoadedMidLand(
        snapshotVersion=manifestVersion,
        embeddingModel=artifactModel,
        artifactPath=midlandArtifactPath,
        npzSha256=actualSha,
        r1Ids=r1Ids,
        r2Ids=r2Ids,
        v1=v1,
        v2=v2,
        m1=m1,
        m2=m2,
        mu1=mu1,
        mu2=mu2,
    )


# ---------------------------------------------------------------------------
# Part 3 — Unit 3.3-3 (T-21): Zero-LLM 5-Mode "Doggo" Retriever & 3-Way Routing
# Spec refs: §3.3 (H1, M6), §3.4, §5.2 (WBS 4.1 5-way ablation)
# ---------------------------------------------------------------------------

VALID_RETRIEVAL_MODES: frozenset[str] = frozenset(
    {"midland", "single_rag", "merged_rag", "bm25", "rrf"}
)

_R2_GRANT_COLUMNS: tuple[str, ...] = (
    "r2_id",
    "source_api",
    "title",
    "agency",
    "exc_agency",
    "category_large",
    "category_mid",
    "hashtags",
    "region",
    "support_text",
    "target_text",
    "valid_from",
    "deadline",
    "detail_url",
    "metadata_json",
)


def filterQueryHardGate(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    todayKst: datetime.date,
    productLine: str | None = None,
    regionFilter: str | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Query-time Hard Gate (§3.3): strict filtering over R'_2, no fallback."""
    colsSql = ", ".join(_R2_GRANT_COLUMNS)
    rows = conn.execute(
        f"SELECT {colsSql} FROM r2_grants "
        "WHERE snapshot_version = ? AND hard_gate_passed = 1 ORDER BY r2_id ASC",
        (snapshotVersion,),
    ).fetchall()

    regionNorm = (regionFilter or "").strip()
    surviving: list[dict[str, Any]] = []
    for row in rows:
        rec: dict[str, Any] = dict(zip(_R2_GRANT_COLUMNS, row))
        try:
            rec["metadata"] = (
                json.loads(rec["metadata_json"]) if rec["metadata_json"] else {}
            )
        except (json.JSONDecodeError, TypeError):
            rec["metadata"] = {}

        gate = evaluateGrantHardGate(rec, todayKst=todayKst, productLine=productLine)
        if not gate.passed:
            continue

        if regionNorm:
            regionVal = rec["region"] or ""
            haystack = (
                regionVal
                + (rec["title"] or "")
                + (rec["support_text"] or "")
                + (rec["hashtags"] or "")
            )
            if "전국" not in regionVal and regionNorm not in haystack:
                continue

        rec["region_unclear"] = gate.regionUnclear
        surviving.append(rec)

    return surviving, {r["r2_id"] for r in surviving}


def searchBm25Fts(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    queryText: str,
    validR2Ids: set[str],
    limit: int = 100,
) -> dict[str, float]:
    """Safe FTS5 BM25 lexical search restricted to Hard-Gate survivors."""
    if not validR2Ids:
        return {}

    tokens = [tok for tok in re.findall(r"[0-9A-Za-z가-힣]+", queryText or "") if len(tok) >= 1][:32]
    if not tokens:
        return {}

    matchExpr = " OR ".join(f'"{tok}"' for tok in tokens)
    try:
        rows = conn.execute(
            "SELECT r2_id, bm25(r2_grants_fts) AS bm25_score "
            "FROM r2_grants_fts WHERE snapshot_version = ? AND r2_grants_fts MATCH ? "
            "ORDER BY bm25_score ASC LIMIT ?",
            (snapshotVersion, matchExpr, int(limit)),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if "fts5" in str(exc).lower():
            return {}
        raise

    rawScores = {
        str(row[0]): max(0.0, -float(row[1]))
        for row in rows
        if str(row[0]) in validR2Ids
    }
    maxRaw = max(rawScores.values(), default=0.0)
    if maxRaw <= 0.0:
        return {}
    return {r2Id: raw / maxRaw for r2Id, raw in rawScores.items()}


_R1_GENERIC_TITLE_TOKENS = loadDomainRules().genericR1TitleTokens


def _hasR1CatalogLexicalMatch(conn: sqlite3.Connection, queryText: str) -> bool:
    """Return True when queryText matches >= 2 distinctive tokens from r1_catalog titles."""
    normalizedQuery = re.sub(r"[^0-9a-z가-힣]", "", (queryText or "").lower())
    if not normalizedQuery:
        return False

    matchedTokens: set[str] = set()
    rows = conn.execute("SELECT title FROM r1_catalog").fetchall()
    for row in rows:
        title = str(row[0] or "").lower()
        for token in re.findall(r"[0-9a-z가-힣]{2,}", title):
            if token in _R1_GENERIC_TITLE_TOKENS:
                continue
            if token in normalizedQuery:
                matchedTokens.add(token)
                if len(matchedTokens) >= 2:
                    return True
    return False


def retrieveDoggo(
    conn: sqlite3.Connection,
    loaded: LoadedMidLand,
    queryText: str,
    queryVec: np.ndarray,
    todayKst: datetime.date,
    retrievalMode: str = "midland",
    productLine: str | None = None,
    regionFilter: str | None = None,
    hasGrantIntent: bool = True,
    topK: int = 3,
    cfg: MidLandConfig = MidLandConfig(),
) -> dict[str, Any]:
    """Zero-LLM 5-mode retriever + total-function 3-way router (§5.2)."""
    if retrievalMode not in VALID_RETRIEVAL_MODES:
        raise ValueError(
            f"retrievalMode must be one of {sorted(VALID_RETRIEVAL_MODES)}, got {retrievalMode!r}"
        )

    qVec = np.asarray(queryVec, dtype=np.float64)
    if qVec.ndim != 1 or not np.all(np.isfinite(qVec)):
        raise ValueError("queryVec must be a 1-D finite vector")
    if qVec.shape[0] != loaded.m1.shape[1]:
        raise ValueError(
            f"queryVec dim {qVec.shape[0]} != model dim {loaded.m1.shape[1]}"
        )
    rawNorm = float(np.linalg.norm(qVec))
    if rawNorm < cfg.minNorm:
        raise ValueError(f"queryVec norm {rawNorm:.6f} < minNorm {cfg.minNorm}")

    q1 = centerQueryVector(qVec, loaded.mu1, cfg.minNorm)
    q2 = centerQueryVector(qVec, loaded.mu2, cfg.minNorm)
    qRaw = (qVec / rawNorm).astype(np.float32)

    if loaded.v1.shape[0] > 0:
        s1Native = np.clip(loaded.v1 @ q1, -1.0, 1.0)
        s1Max = float(max(0.0, np.max(s1Native)))
    else:
        s1Max = 0.0
    aAll = (
        np.maximum(0.0, np.clip(loaded.m1 @ q1, -1.0, 1.0))
        if loaded.m1.shape[0] > 0
        else np.zeros(0, dtype=np.float32)
    )

    # Top-k1 anchors with a_i > 0, deterministic tie-break (a_i DESC, r1_id ASC)
    positiveIdx = [i for i in range(aAll.shape[0]) if aAll[i] > 0.0]
    positiveIdx.sort(key=lambda i: (-float(aAll[i]), str(loaded.r1Ids[i])))
    anchorIdx = positiveIdx[: cfg.k1]
    sumA = float(np.sum(aAll[anchorIdx])) if anchorIdx else 0.0
    tildeA = {
        idx: float(aAll[idx]) / (sumA + cfg.delta) for idx in anchorIdx
    }

    anchorIds = [str(loaded.r1Ids[idx]) for idx in anchorIdx]
    catalogById: dict[str, dict[str, Any]] = {}
    if anchorIds:
        ph = ", ".join("?" for _ in anchorIds)
        for row in conn.execute(
            "SELECT r1_id, product_line, ksic_code, title, specs_text, admin_bridge_tags "
            f"FROM r1_catalog WHERE r1_id IN ({ph})",
            tuple(anchorIds),
        ):
            catalogById[str(row[0])] = {
                "r1_id": row[0],
                "product_line": row[1],
                "ksic_code": row[2],
                "title": row[3],
                "specs_text": row[4],
                "admin_bridge_tags": row[5],
            }
    matchedR1Full: list[dict[str, Any]] = []
    for idx in anchorIdx:
        r1Id = str(loaded.r1Ids[idx])
        entry = dict(catalogById.get(r1Id, {"r1_id": r1Id}))
        entry["score"] = float(tildeA[idx])
        matchedR1Full.append(entry)

    validGrants, validIdSet = filterQueryHardGate(
        conn, loaded.snapshotVersion, todayKst, productLine=productLine, regionFilter=regionFilter
    )
    r2IndexById = {rid: idx for idx, rid in enumerate(loaded.r2Ids)}
    validIndices: list[int] = []
    alignedGrants: list[dict[str, Any]] = []
    for rec in validGrants:
        idx = r2IndexById.get(rec["r2_id"])
        if idx is not None:
            validIndices.append(idx)
            alignedGrants.append(rec)

    if not validIndices:
        s2Max = 0.0
        sMidMax = 0.0
        grantScores = np.zeros(0, dtype=np.float32)
    else:
        v2Sub = loaded.v2[validIndices]
        m2Sub = loaded.m2[validIndices]
        s2Native = np.maximum(0.0, np.clip(v2Sub @ q2, -1.0, 1.0))
        s2Max = float(np.max(s2Native))
        grantScores = np.zeros(len(validIndices), dtype=np.float32)

        if retrievalMode == "midland":
            sDirect = np.maximum(0.0, np.clip(m2Sub @ q2, -1.0, 1.0))
            resonance = np.zeros(len(validIndices), dtype=np.float64)
            for idx in anchorIdx:
                simsAnchor = clampedCosineMatrix(
                    loaded.m1[idx : idx + 1], m2Sub
                )
                wRaw, _ = computeGravityWeightsFromCosine(simsAnchor, cfg)
                wRow = wRaw[0].astype(np.float64)
                maxW = float(np.max(wRow))
                wPeak = wRow / (maxW + cfg.delta) if maxW > 0.0 else wRow
                resonance += tildeA[idx] * wPeak
            grantScores = (
                cfg.alpha * sDirect + (1.0 - cfg.alpha) * resonance
            ).astype(np.float32)
        elif retrievalMode == "single_rag":
            grantScores = s2Native.astype(np.float32)
        elif retrievalMode == "merged_rag":
            grantScores = np.maximum(
                0.0, np.clip(v2Sub @ qRaw, -1.0, 1.0)
            ).astype(np.float32)
        elif retrievalMode == "bm25":
            lex = searchBm25Fts(conn, loaded.snapshotVersion, queryText, validIdSet)
            for k, rec in enumerate(alignedGrants):
                grantScores[k] = float(lex.get(rec["r2_id"], 0.0))
        else:
            lex = searchBm25Fts(conn, loaded.snapshotVersion, queryText, validIdSet)
            vecOrder = sorted(
                range(len(alignedGrants)),
                key=lambda k: (-float(s2Native[k]), str(alignedGrants[k]["r2_id"])),
            )
            rank1 = {k: rank + 1 for rank, k in enumerate(vecOrder)}
            lexOrder = sorted(lex.items(), key=lambda kv: (-kv[1], kv[0]))
            rank2 = {rid: rank + 1 for rank, (rid, _) in enumerate(lexOrder)}
            maxRrf = 2.0 / (cfg.rrfK + 1)
            for k, rec in enumerate(alignedGrants):
                score = 1.0 / (cfg.rrfK + rank1[k])
                r2Rank = rank2.get(rec["r2_id"])
                if r2Rank is not None:
                    score += 1.0 / (cfg.rrfK + r2Rank)
                grantScores[k] = np.float32(score / maxRrf)

        sMidMax = float(np.max(grantScores))

    ranked = sorted(
        range(len(alignedGrants)),
        key=lambda k: (
            -float(grantScores[k]) if len(alignedGrants) else 0.0,
            str(alignedGrants[k].get("deadline") or ""),
            str(alignedGrants[k]["r2_id"]),
        ),
    )
    topIdx = ranked[: max(0, int(topK))]
    matchedGrants: list[dict[str, Any]] = []
    for k in topIdx:
        out = dict(alignedGrants[k])
        out["score"] = float(grantScores[k])
        matchedGrants.append(out)

    # Total-function 3-Way Routing (§5.2 + thetaS2 cross guard + hybrid R1 rescue)
    if (
        hasGrantIntent
        and len(validIndices) > 0
        and max(s1Max, s2Max) >= cfg.thetaNoise
        and s2Max >= cfg.thetaS2
        and sMidMax >= cfg.thetaCross
    ):
        route = "CROSS_DOMAIN_MIDLAND"
        matchedR1 = matchedR1Full[: cfg.k1]
    elif max(s1Max, s2Max) >= cfg.thetaNoise and s1Max >= cfg.thetaR1:
        route = "SINGLE_DOMAIN_R1"
        matchedGrants = []
        matchedR1 = matchedR1Full[: cfg.k1]
    elif (
        not hasGrantIntent
        and len(matchedR1Full) > 0
        and s1Max >= 0.20
        and _hasR1CatalogLexicalMatch(conn, queryText)
    ):
        route = "SINGLE_DOMAIN_R1"
        matchedGrants = []
        matchedR1 = matchedR1Full[: cfg.k1]
    else:
        route = "OUT_OF_DOMAIN"
        matchedGrants = []
        matchedR1 = []

    return {
        "route": route,
        "retrievalMode": retrievalMode,
        "snapshotVersion": loaded.snapshotVersion,
        "matchedGrants": matchedGrants,
        "matchedR1": matchedR1,
        "scores": {
            "s1Max": s1Max,
            "s2Max": s2Max,
            "sMidMax": sMidMax,
        },
        "validGrantCount": len(validIndices),
    }
