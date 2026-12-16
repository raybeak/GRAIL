"""TD-01 fault-injection tests for swap-before-DB-commit and .bak rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from intraRag.catalogBridgeStore import (
    beginSnapshot,
    initDatabase,
    insertR2GrantsAndFts,
    openConnection,
    upsertR1Catalog,
)
from intraRag.dimensionalMapper import _fileSha256, _saveNpzAtomic
from intraRag.middleSpaceEngine import (
    MidLandConfig,
    buildAndSaveMidLandSnapshot,
    loadActiveMidLandSnapshot,
)


def _unitRows(rng: np.random.Generator, count: int, dim: int = 16) -> np.ndarray:
    mat = rng.normal(size=(count, dim)).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.maximum(norms, 1e-12)).astype(np.float32)


class TestTd01AtomicRollback(unittest.TestCase):
    def _prepareEnv(self, tmpDir: Path):
        dbPath = tmpDir / "test.db"
        inputsDir = tmpDir / "inputs"
        inputsDir.mkdir(parents=True, exist_ok=True)
        r1Path = tmpDir / "r1_static.npz"
        r2PathV1 = inputsDir / "r2_v1.npz"
        r2PathV2 = inputsDir / "r2_v2.npz"
        midlandPath = tmpDir / "midland.npz"

        conn = openConnection(dbPath)
        initDatabase(conn)

        r1Records = [
            {
                "r1_id": "R1_SYN_01",
                "product_line": "LINE_A",
                "ksic_code": "2391x",
                "title": "Synthetic Unit 01",
                "specs_text": "Synthetic baseline unit 01",
                "admin_bridge_tags": "synthetic",
                "metadata_json": {"power": "manual"},
            },
            {
                "r1_id": "R1_SYN_02",
                "product_line": "LINE_B",
                "ksic_code": "2925x",
                "title": "Synthetic Unit 02",
                "specs_text": "Synthetic baseline unit 02",
                "admin_bridge_tags": "synthetic",
                "metadata_json": {"power": "electric"},
            },
        ]
        upsertR1Catalog(conn, r1Records)

        rng = np.random.default_rng(20261215)
        v1 = _unitRows(rng, 2, 16)
        mu1 = np.mean(v1, axis=0).astype(np.float32)
        r1Hash = "1" * 64
        _saveNpzAtomic(
            r1Path,
            v1=v1,
            mu1=mu1,
            r1_ids=np.asarray(["R1_SYN_01", "R1_SYN_02"], dtype=str),
            r1_content_hash=np.asarray(r1Hash),
            embedding_model=np.asarray("synthetic-embed-16"),
        )

        def registerVersion(ver: str, r2Path: Path, seedOffset: int):
            v2 = _unitRows(np.random.default_rng(20261215 + seedOffset), 2, 16)
            mu2 = np.mean(v2, axis=0).astype(np.float32)
            r2Ids = [f"R2_{ver}_01", f"R2_{ver}_02"]
            grants = [
                {
                    "r2_id": gid,
                    "source_api": "synthetic",
                    "title": f"Grant {gid}",
                    "agency": "Synthetic Agency",
                    "region": "ALL",
                    "support_text": "Synthetic grant support",
                    "target_text": "Synthetic target",
                    "valid_from": "2026-01-01",
                    "deadline": "2027-01-01",
                    "detail_url": "https://example.invalid/grant",
                    "hard_gate_passed": 1,
                    "content_hash": "2" * 64,
                    "metadata_json": {},
                }
                for gid in r2Ids
            ]
            beginSnapshot(conn, ver, "synthetic-embed-16", 16, r1Hash, len(grants))
            insertR2GrantsAndFts(conn, ver, grants)
            _saveNpzAtomic(
                r2Path,
                v2=v2,
                mu2=mu2,
                r2_ids=np.asarray(r2Ids, dtype=str),
                snapshot_version=np.asarray(ver),
                embedding_model=np.asarray("synthetic-embed-16"),
            )

        registerVersion("v1", r2PathV1, 1)
        return conn, r1Path, r2PathV1, r2PathV2, midlandPath, registerVersion

    def test_01_db_failure_rolls_back_existing_npz_via_bak(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn, r1Path, r2V1, r2V2, midlandPath, registerVersion = self._prepareEnv(Path(tmp))
            try:
                cfg = MidLandConfig()
                res1 = buildAndSaveMidLandSnapshot(
                    conn, "v1", r1Path, r2V1, midlandPath, cfg=cfg, expectedModel="synthetic-embed-16"
                )
                v1Sha = _fileSha256(midlandPath)
                self.assertEqual(v1Sha, res1["npzSha256"])
                registerVersion("v2", r2V2, 2)

                with mock.patch(
                    "intraRag.middleSpaceEngine.activateAndBurnOldSnapshots",
                    side_effect=RuntimeError("simulated DB commit failure"),
                ):
                    with self.assertRaises(RuntimeError):
                        buildAndSaveMidLandSnapshot(
                            conn, "v2", r1Path, r2V2, midlandPath, cfg=cfg, expectedModel="synthetic-embed-16"
                        )

                self.assertTrue(midlandPath.exists())
                self.assertEqual(_fileSha256(midlandPath), v1Sha)
                self.assertFalse(midlandPath.with_name(f".{midlandPath.stem}.staging.npz").exists())
                self.assertFalse(midlandPath.with_name(f".{midlandPath.stem}.bak.npz").exists())
                loaded = loadActiveMidLandSnapshot(conn, midlandPath, expectedModel="synthetic-embed-16")
                self.assertEqual(loaded.snapshotVersion, "v1")
            finally:
                conn.close()

    def test_02_db_failure_removes_uncommitted_new_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn, r1Path, r2V1, _r2V2, midlandPath, _register = self._prepareEnv(Path(tmp))
            try:
                with mock.patch(
                    "intraRag.middleSpaceEngine.activateAndBurnOldSnapshots",
                    side_effect=RuntimeError("simulated initial DB failure"),
                ):
                    with self.assertRaises(RuntimeError):
                        buildAndSaveMidLandSnapshot(
                            conn, "v1", r1Path, r2V1, midlandPath, expectedModel="synthetic-embed-16"
                        )

                self.assertFalse(midlandPath.exists())
                self.assertFalse(midlandPath.with_name(f".{midlandPath.stem}.staging.npz").exists())
                self.assertFalse(midlandPath.with_name(f".{midlandPath.stem}.bak.npz").exists())
            finally:
                conn.close()

    def test_03_os_replace_failure_never_commits_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn, r1Path, r2V1, r2V2, midlandPath, registerVersion = self._prepareEnv(Path(tmp))
            try:
                buildAndSaveMidLandSnapshot(
                    conn, "v1", r1Path, r2V1, midlandPath, expectedModel="synthetic-embed-16"
                )
                v1Sha = _fileSha256(midlandPath)
                registerVersion("v2", r2V2, 2)

                realReplace = __import__("os").replace

                def failOnFinalSwap(src, dst):
                    if Path(dst) == midlandPath:
                        raise OSError("simulated atomic rename failure")
                    return realReplace(src, dst)

                with (
                    mock.patch(
                        "intraRag.middleSpaceEngine.os.replace",
                        side_effect=failOnFinalSwap,
                    ),
                    mock.patch("intraRag.middleSpaceEngine.activateAndBurnOldSnapshots") as spyDb,
                ):
                    with self.assertRaises(OSError):
                        buildAndSaveMidLandSnapshot(
                            conn, "v2", r1Path, r2V2, midlandPath, expectedModel="synthetic-embed-16"
                        )
                    self.assertEqual(spyDb.call_count, 0)

                self.assertEqual(_fileSha256(midlandPath), v1Sha)
                self.assertFalse(midlandPath.with_name(f".{midlandPath.stem}.staging.npz").exists())
                self.assertFalse(midlandPath.with_name(f".{midlandPath.stem}.bak.npz").exists())
                loaded = loadActiveMidLandSnapshot(conn, midlandPath, expectedModel="synthetic-embed-16")
                self.assertEqual(loaded.snapshotVersion, "v1")
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
