"""SQLite store (PostgreSQL-compatible DDL), FTS5 sync, Build-Then-Swap burn, and embedding cache (WBS 3.1)."""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np


SCHEMA_VERSION = "v001_initial"

DDL_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version TEXT PRIMARY KEY NOT NULL,
        applied_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS snapshot_manifest (
        snapshot_version TEXT PRIMARY KEY NOT NULL,
        embedding_model TEXT NOT NULL,
        embedding_dim INTEGER NOT NULL,
        r1_content_hash TEXT NOT NULL,
        r2_count INTEGER NOT NULL,
        npz_sha256 TEXT NOT NULL,
        is_active INTEGER NOT NULL CHECK (is_active IN (0, 1)),
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS r1_catalog (
        r1_id TEXT PRIMARY KEY NOT NULL,
        product_line TEXT NOT NULL CHECK (product_line IN ('LINE_A', 'LINE_B', 'LINE_C')),
        ksic_code TEXT NOT NULL,
        title TEXT NOT NULL,
        specs_text TEXT NOT NULL,
        admin_bridge_tags TEXT NOT NULL,
        metadata_json TEXT NOT NULL CHECK (json_valid(metadata_json)),
        content_hash TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS r2_grants (
        snapshot_version TEXT NOT NULL REFERENCES snapshot_manifest(snapshot_version) ON DELETE CASCADE,
        r2_id TEXT NOT NULL,
        source_api TEXT NOT NULL,
        title TEXT NOT NULL,
        agency TEXT NOT NULL,
        exc_agency TEXT NOT NULL DEFAULT '',
        category_large TEXT NOT NULL DEFAULT '',
        category_mid TEXT NOT NULL DEFAULT '',
        hashtags TEXT NOT NULL DEFAULT '',
        region TEXT NOT NULL,
        support_text TEXT NOT NULL,
        target_text TEXT NOT NULL,
        valid_from TEXT NOT NULL,
        deadline TEXT NOT NULL,
        detail_url TEXT NOT NULL,
        negative_flags TEXT NOT NULL CHECK (json_valid(negative_flags)),
        hard_gate_passed INTEGER NOT NULL CHECK (hard_gate_passed IN (0, 1)),
        metadata_json TEXT NOT NULL CHECK (json_valid(metadata_json)),
        content_hash TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        PRIMARY KEY (snapshot_version, r2_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS embedding_cache (
        model_name TEXT NOT NULL,
        field_hash TEXT NOT NULL,
        dim INTEGER NOT NULL,
        vector_blob BLOB NOT NULL,
        created_at TEXT NOT NULL,
        last_used_at TEXT NOT NULL,
        PRIMARY KEY (model_name, field_hash)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS midland_edges (
        r1_id TEXT NOT NULL REFERENCES r1_catalog(r1_id) ON DELETE CASCADE,
        r2_id TEXT NOT NULL,
        snapshot_version TEXT NOT NULL,
        cosine_distance REAL NOT NULL,
        raw_weight REAL NOT NULL,
        norm_weight REAL NOT NULL,
        rank_order INTEGER NOT NULL,
        PRIMARY KEY (r1_id, r2_id, snapshot_version),
        FOREIGN KEY (snapshot_version, r2_id)
            REFERENCES r2_grants(snapshot_version, r2_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS eval_logs (
        log_id TEXT PRIMARY KEY NOT NULL,
        eval_mode INTEGER NOT NULL CHECK (eval_mode IN (0, 1)),
        snapshot_version TEXT NOT NULL,
        retrieval_mode TEXT NOT NULL,
        route_taken TEXT NOT NULL,
        latency_ms REAL NOT NULL,
        top_r2_ids_json TEXT NOT NULL CHECK (json_valid(top_r2_ids_json)),
        guardrail_flags_json TEXT NOT NULL CHECK (json_valid(guardrail_flags_json)),
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS r2_grants_fts USING fts5(
        snapshot_version UNINDEXED,
        r2_id UNINDEXED,
        title,
        support_text,
        target_text,
        hashtags
    );
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_snapshot_manifest_single_active
        ON snapshot_manifest(is_active) WHERE is_active = 1;
    """,
)


def utcNowIso(nowUtc: datetime.datetime | None = None) -> str:
    """Return a canonical UTC ISO-8601 timestamp string ending in 'Z'."""
    dt = nowUtc or datetime.datetime.now(datetime.timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    else:
        dt = dt.astimezone(datetime.timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def computeCanonicalHash(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical JSON."""
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def openConnection(dbPath: Path) -> sqlite3.Connection:
    """Open a SQLite connection with FK enforcement, 16 MB cache cap, and WAL mode."""
    dbPath.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(dbPath))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA cache_size = -16000;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def initDatabase(conn: sqlite3.Connection, nowUtc: datetime.datetime | None = None) -> None:
    """Create all schema tables and register the initial migration version."""
    with conn:
        for stmt in DDL_STATEMENTS:
            conn.execute(stmt)
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?);",
            (SCHEMA_VERSION, utcNowIso(nowUtc)),
        )


def upsertR1Catalog(
    conn: sqlite3.Connection,
    records: list[dict[str, Any]],
    nowUtc: datetime.datetime | None = None,
) -> dict[str, int]:
    """Upsert cleaned R'_1 records and invalidate stale midland_edges on content changes."""
    timestamp = utcNowIso(nowUtc)
    counts = {"inserted": 0, "updated": 0, "unchanged": 0}

    with conn:
        existingRows = {
            row["r1_id"]: row["content_hash"]
            for row in conn.execute("SELECT r1_id, content_hash FROM r1_catalog;")
        }
        changedIds: list[str] = []

        for rec in records:
            r1Id = str(rec["r1_id"])
            metaObj = rec.get("metadata_json", {})
            metaStr = metaObj if isinstance(metaObj, str) else json.dumps(metaObj, ensure_ascii=False, sort_keys=True)
            canonicalPayload = {
                "r1_id": r1Id,
                "product_line": str(rec["product_line"]),
                "ksic_code": str(rec["ksic_code"]),
                "title": str(rec["title"]),
                "specs_text": str(rec["specs_text"]),
                "admin_bridge_tags": str(rec["admin_bridge_tags"]),
                "metadata_json": json.loads(metaStr) if isinstance(metaObj, str) else metaObj,
            }
            contentHash = computeCanonicalHash(canonicalPayload)

            if r1Id not in existingRows:
                counts["inserted"] += 1
            elif existingRows[r1Id] != contentHash:
                counts["updated"] += 1
                changedIds.append(r1Id)
            else:
                counts["unchanged"] += 1
                continue

            conn.execute(
                """
                INSERT INTO r1_catalog (
                    r1_id, product_line, ksic_code, title, specs_text,
                    admin_bridge_tags, metadata_json, content_hash, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(r1_id) DO UPDATE SET
                    product_line = excluded.product_line,
                    ksic_code = excluded.ksic_code,
                    title = excluded.title,
                    specs_text = excluded.specs_text,
                    admin_bridge_tags = excluded.admin_bridge_tags,
                    metadata_json = excluded.metadata_json,
                    content_hash = excluded.content_hash,
                    updated_at = excluded.updated_at;
                """,
                (
                    r1Id,
                    str(rec["product_line"]),
                    str(rec["ksic_code"]),
                    str(rec["title"]),
                    str(rec["specs_text"]),
                    str(rec["admin_bridge_tags"]),
                    metaStr,
                    contentHash,
                    timestamp,
                ),
            )

        if changedIds:
            placeholders = ",".join("?" for _ in changedIds)
            conn.execute(f"DELETE FROM midland_edges WHERE r1_id IN ({placeholders});", changedIds)

    return counts


def beginSnapshot(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    embeddingModel: str,
    embeddingDim: int,
    r1ContentHash: str,
    r2Count: int,
    npzSha256: str = "",
    nowUtc: datetime.datetime | None = None,
) -> None:
    """Register an inactive snapshot manifest row prior to Build-Then-Swap ingestion."""
    with conn:
        conn.execute(
            """
            INSERT INTO snapshot_manifest (
                snapshot_version, embedding_model, embedding_dim,
                r1_content_hash, r2_count, npz_sha256, is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?);
            """,
            (
                snapshotVersion,
                embeddingModel,
                int(embeddingDim),
                r1ContentHash,
                int(r2Count),
                npzSha256,
                utcNowIso(nowUtc),
            ),
        )


def insertR2GrantsAndFts(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    grants: list[dict[str, Any]],
    nowUtc: datetime.datetime | None = None,
) -> dict[str, int]:
    """Insert normalized R'_2 grants for snapshotVersion and index passing rows into FTS5."""
    fetchedAt = utcNowIso(nowUtc)
    inserted = 0
    ftsIndexed = 0

    with conn:
        for grant in grants:
            negFlags = grant.get("negative_flags", [])
            negJson = negFlags if isinstance(negFlags, str) else json.dumps(negFlags, ensure_ascii=False)
            metaObj = grant.get("metadata_json", {})
            metaJson = metaObj if isinstance(metaObj, str) else json.dumps(metaObj, ensure_ascii=False, sort_keys=True)
            hardGatePassed = 1 if int(grant.get("hard_gate_passed", 0)) == 1 else 0

            conn.execute(
                """
                INSERT INTO r2_grants (
                    snapshot_version, r2_id, source_api, title, agency, exc_agency,
                    category_large, category_mid, hashtags, region, support_text,
                    target_text, valid_from, deadline, detail_url, negative_flags,
                    hard_gate_passed, metadata_json, content_hash, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    snapshotVersion,
                    str(grant["r2_id"]),
                    str(grant["source_api"]),
                    str(grant["title"]),
                    str(grant["agency"]),
                    str(grant.get("exc_agency", "")),
                    str(grant.get("category_large", "")),
                    str(grant.get("category_mid", "")),
                    str(grant.get("hashtags", "")),
                    str(grant["region"]),
                    str(grant["support_text"]),
                    str(grant["target_text"]),
                    str(grant["valid_from"]),
                    str(grant["deadline"]),
                    str(grant["detail_url"]),
                    negJson,
                    hardGatePassed,
                    metaJson,
                    str(grant["content_hash"]),
                    str(grant.get("fetched_at") or fetchedAt),
                ),
            )
            inserted += 1

            if hardGatePassed == 1:
                conn.execute(
                    """
                    INSERT INTO r2_grants_fts (
                        snapshot_version, r2_id, title, support_text, target_text, hashtags
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        snapshotVersion,
                        str(grant["r2_id"]),
                        str(grant["title"]),
                        str(grant["support_text"]),
                        str(grant["target_text"]),
                        str(grant.get("hashtags", "")),
                    ),
                )
                ftsIndexed += 1

    return {"inserted": inserted, "ftsIndexed": ftsIndexed}


def activateAndBurnOldSnapshots(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    npzSha256: str | None = None,
) -> dict[str, int]:
    """Atomically verify FTS parity, flip active manifest, delete old FTS rows, and burn old manifests."""
    with conn:
        manifestRow = conn.execute(
            "SELECT snapshot_version FROM snapshot_manifest WHERE snapshot_version = ?;",
            (snapshotVersion,),
        ).fetchone()
        if manifestRow is None:
            raise ValueError(f"Unknown snapshot_version: {snapshotVersion}")

        activeGrantList = [
            row["r2_id"]
            for row in conn.execute(
                "SELECT r2_id FROM r2_grants WHERE snapshot_version = ? AND hard_gate_passed = 1;",
                (snapshotVersion,),
            )
        ]
        ftsGrantList = [
            row["r2_id"]
            for row in conn.execute(
                "SELECT r2_id FROM r2_grants_fts WHERE snapshot_version = ?;",
                (snapshotVersion,),
            )
        ]
        activeGrantIds = set(activeGrantList)
        ftsGrantIds = set(ftsGrantList)
        if len(activeGrantList) != len(ftsGrantList) or activeGrantIds != ftsGrantIds:
            raise RuntimeError(
                f"FTS parity mismatch for {snapshotVersion}: "
                f"grants={len(activeGrantList)} vs fts={len(ftsGrantList)}"
            )

        conn.execute("UPDATE snapshot_manifest SET is_active = 0 WHERE snapshot_version != ?;", (snapshotVersion,))
        if npzSha256 is not None:
            conn.execute(
                "UPDATE snapshot_manifest SET is_active = 1, npz_sha256 = ? WHERE snapshot_version = ?;",
                (npzSha256, snapshotVersion),
            )
        else:
            conn.execute(
                "UPDATE snapshot_manifest SET is_active = 1 WHERE snapshot_version = ?;",
                (snapshotVersion,),
            )

        ftsDeleted = conn.execute(
            "DELETE FROM r2_grants_fts WHERE snapshot_version != ?;",
            (snapshotVersion,),
        ).rowcount
        manifestsBurned = conn.execute(
            "DELETE FROM snapshot_manifest WHERE snapshot_version != ?;",
            (snapshotVersion,),
        ).rowcount

    return {
        "activeFtsCount": len(ftsGrantIds),
        "ftsDeleted": int(ftsDeleted),
        "manifestsBurned": int(manifestsBurned),
    }


def buildAndSwapR2Snapshot(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    embeddingModel: str,
    embeddingDim: int,
    r1ContentHash: str,
    grants: list[dict[str, Any]],
    npzSha256: str = "",
    nowUtc: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Execute Build-Then-Swap inside a single atomic SQLite transaction for crash/retry safety."""
    ts = utcNowIso(nowUtc)
    activeCount = sum(1 for g in grants if int(g.get("hard_gate_passed", 0)) == 1)
    inserted = 0
    ftsIndexed = 0

    with conn:
        conn.execute(
            """
            INSERT INTO snapshot_manifest (
                snapshot_version, embedding_model, embedding_dim,
                r1_content_hash, r2_count, npz_sha256, is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?);
            """,
            (
                snapshotVersion,
                embeddingModel,
                int(embeddingDim),
                r1ContentHash,
                activeCount,
                npzSha256,
                ts,
            ),
        )

        for grant in grants:
            negFlags = grant.get("negative_flags", [])
            negJson = negFlags if isinstance(negFlags, str) else json.dumps(negFlags, ensure_ascii=False)
            metaObj = grant.get("metadata_json", {})
            metaJson = metaObj if isinstance(metaObj, str) else json.dumps(metaObj, ensure_ascii=False, sort_keys=True)
            hardGatePassed = 1 if int(grant.get("hard_gate_passed", 0)) == 1 else 0

            conn.execute(
                """
                INSERT INTO r2_grants (
                    snapshot_version, r2_id, source_api, title, agency, exc_agency,
                    category_large, category_mid, hashtags, region, support_text,
                    target_text, valid_from, deadline, detail_url, negative_flags,
                    hard_gate_passed, metadata_json, content_hash, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    snapshotVersion,
                    str(grant["r2_id"]),
                    str(grant["source_api"]),
                    str(grant["title"]),
                    str(grant["agency"]),
                    str(grant.get("exc_agency", "")),
                    str(grant.get("category_large", "")),
                    str(grant.get("category_mid", "")),
                    str(grant.get("hashtags", "")),
                    str(grant["region"]),
                    str(grant["support_text"]),
                    str(grant["target_text"]),
                    str(grant["valid_from"]),
                    str(grant["deadline"]),
                    str(grant["detail_url"]),
                    negJson,
                    hardGatePassed,
                    metaJson,
                    str(grant["content_hash"]),
                    str(grant.get("fetched_at") or ts),
                ),
            )
            inserted += 1

            if hardGatePassed == 1:
                conn.execute(
                    """
                    INSERT INTO r2_grants_fts (
                        snapshot_version, r2_id, title, support_text, target_text, hashtags
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        snapshotVersion,
                        str(grant["r2_id"]),
                        str(grant["title"]),
                        str(grant["support_text"]),
                        str(grant["target_text"]),
                        str(grant.get("hashtags", "")),
                    ),
                )
                ftsIndexed += 1

        activeGrantList = [
            row["r2_id"]
            for row in conn.execute(
                "SELECT r2_id FROM r2_grants WHERE snapshot_version = ? AND hard_gate_passed = 1;",
                (snapshotVersion,),
            )
        ]
        ftsGrantList = [
            row["r2_id"]
            for row in conn.execute(
                "SELECT r2_id FROM r2_grants_fts WHERE snapshot_version = ?;",
                (snapshotVersion,),
            )
        ]
        if len(activeGrantList) != len(ftsGrantList) or set(activeGrantList) != set(ftsGrantList):
            raise RuntimeError(
                f"FTS parity mismatch for {snapshotVersion}: "
                f"grants={len(activeGrantList)} vs fts={len(ftsGrantList)}"
            )

        conn.execute("UPDATE snapshot_manifest SET is_active = 0 WHERE snapshot_version != ?;", (snapshotVersion,))
        conn.execute("UPDATE snapshot_manifest SET is_active = 1 WHERE snapshot_version = ?;", (snapshotVersion,))
        ftsDeleted = conn.execute(
            "DELETE FROM r2_grants_fts WHERE snapshot_version != ?;",
            (snapshotVersion,),
        ).rowcount
        manifestsBurned = conn.execute(
            "DELETE FROM snapshot_manifest WHERE snapshot_version != ?;",
            (snapshotVersion,),
        ).rowcount

    return {
        "insertStats": {"inserted": inserted, "ftsIndexed": ftsIndexed},
        "swapStats": {
            "activeFtsCount": len(ftsGrantList),
            "ftsDeleted": int(ftsDeleted),
            "manifestsBurned": int(manifestsBurned),
        },
    }


def getCachedEmbedding(
    conn: sqlite3.Connection,
    modelName: str,
    fieldHash: str,
    nowUtc: datetime.datetime | None = None,
) -> np.ndarray | None:
    """Fetch a validated float32 vector from embedding_cache and refresh last_used_at."""
    row = conn.execute(
        "SELECT dim, vector_blob FROM embedding_cache WHERE model_name = ? AND field_hash = ?;",
        (modelName, fieldHash),
    ).fetchone()
    if row is None:
        return None

    dim = int(row["dim"])
    blob = bytes(row["vector_blob"])
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.shape != (dim,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Corrupt cached embedding for ({modelName}, {fieldHash})")

    with conn:
        conn.execute(
            "UPDATE embedding_cache SET last_used_at = ? WHERE model_name = ? AND field_hash = ?;",
            (utcNowIso(nowUtc), modelName, fieldHash),
        )
    return arr.copy()


def putCachedEmbedding(
    conn: sqlite3.Connection,
    modelName: str,
    fieldHash: str,
    vector: np.ndarray,
    nowUtc: datetime.datetime | None = None,
) -> None:
    """Validate and persist a finite float32 embedding vector in embedding_cache."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Embedding must be a non-empty 1D vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding contains NaN or Inf values")

    ts = utcNowIso(nowUtc)
    with conn:
        conn.execute(
            """
            INSERT INTO embedding_cache (
                model_name, field_hash, dim, vector_blob, created_at, last_used_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_name, field_hash) DO UPDATE SET
                dim = excluded.dim,
                vector_blob = excluded.vector_blob,
                last_used_at = excluded.last_used_at;
            """,
            (modelName, fieldHash, int(arr.size), sqlite3.Binary(arr.tobytes()), ts, ts),
        )


def pruneExpiredCache(
    conn: sqlite3.Connection,
    ttlDays: int = 45,
    nowUtc: datetime.datetime | None = None,
) -> int:
    """Delete embedding_cache entries older than ttlDays based on UTC last_used_at."""
    if ttlDays <= 0:
        raise ValueError("ttlDays must be positive")
    ref = nowUtc or datetime.datetime.now(datetime.timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=datetime.timezone.utc)
    else:
        ref = ref.astimezone(datetime.timezone.utc)
    cutoffIso = utcNowIso(ref - datetime.timedelta(days=ttlDays))
    with conn:
        deleted = conn.execute(
            "DELETE FROM embedding_cache WHERE last_used_at < ?;",
            (cutoffIso,),
        ).rowcount
    return int(deleted)
