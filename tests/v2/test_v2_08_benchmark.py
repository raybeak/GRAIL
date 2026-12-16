import inspect
import json
import os
import subprocess
import sys
import unittest

import numpy as np

import intraRag.v2.benchmarkV2 as benchmarkV2
from intraRag.v2.benchmarkV2 import (
    BenchmarkCaseMetrics,
    BenchmarkSuiteReport,
    independentBruteForceTopK,
    peakOsRssBytes,
    runV2BenchmarkSuite,
)
from intraRag.v2.gravityAstar import GravityAstarConfig, buildBranchGeometries
from intraRag.v2.hardGatePruning import runHardGatePrunedSearch
from intraRag.v2.midlandPointer import LeafVectorRecord, buildMidLandDotIndex
from intraRag.v2.topology import buildStrict2BodyBt


DIM = 4096
RSS_LIMIT = 250_000_000


def _buildKnownFixture():
    vectors = np.zeros((5, DIM), dtype=np.float32)
    vectors[0, :2] = (1.0, 0.1)
    vectors[1, 1] = 1.0
    vectors[2, :2] = (1.0, -0.1)
    vectors[3, 0] = -1.0
    vectors[4, 0] = 1.0
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    query = np.zeros(DIM, dtype=np.float32)
    query[0] = 1.0
    leafIds = [f"leaf{i}" for i in range(5)]
    manifest = buildStrict2BodyBt(leafIds)
    records = [
        LeafVectorRecord(
            leafId=leafIds[i],
            sourceId=f"src_{leafIds[i]}",
            sourceSha256=format((i + 1) % 16, "x") * 64,
            vector=vectors[i],
        )
        for i in range(5)
    ]
    index = buildMidLandDotIndex(manifest, records, expectedDim=DIM)
    geometries = buildBranchGeometries(index)
    config = GravityAstarConfig(cosThreshold=-1.0, coneRadius=10.0, maxHops=3, topK=3)
    return index, geometries, config, vectors, query, leafIds


class BenchmarkV2GateTest(unittest.TestCase):
    def test_01_full_benchmark_n3_4_5_7_and_per_n_invariants(self):
        report = runV2BenchmarkSuite(dim=DIM, leafCounts=(3, 4, 5, 7), seed=20261215)
        self.assertIsInstance(report, BenchmarkSuiteReport)
        self.assertIs(report.allPassed, True)
        self.assertEqual(len(report.cases), 4)
        self.assertEqual([case.leafCount for case in report.cases], [3, 4, 5, 7])
        self.assertGreaterEqual(report.worstRecallAt3, 1.0 - 1e-6)
        self.assertEqual(report.totalInvalidAt3, 0)
        self.assertEqual(report.totalM13Rebuilds, 0)
        self.assertEqual(report.totalFailOpen, 0)
        self.assertEqual(report.overSmoothingRegressions, 0)
        self.assertLess(report.maxOsPeakRssBytes, RSS_LIMIT)

        for case in report.cases:
            with self.subTest(leafCount=case.leafCount):
                self.assertIsInstance(case, BenchmarkCaseMetrics)
                self.assertGreaterEqual(case.recallAt3, case.bruteForceRecallAt3 - 1e-6)
                self.assertEqual(case.invalidAt3, 0)
                self.assertEqual(case.m13Rebuilds, 0)
                self.assertEqual(case.failOpenCount, 0)
                self.assertGreater(case.minScoreMargin, 0.0)
                self.assertIs(case.distinctSiblingLeaves, True)
                self.assertGreater(case.tracemallocPeakBytes, 0)
                self.assertLess(case.osPeakRssBytes, RSS_LIMIT)
                self.assertIs(case.passed, True)
        self.assertEqual(peakOsRssBytes(), report.maxOsPeakRssBytes)

    def test_02_fresh_subprocess_os_peak_rss_under_250mb(self):
        projectRoot = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = "src"
        code = (
            "import json; "
            "from intraRag.v2.benchmarkV2 import runV2BenchmarkSuite; "
            "r=runV2BenchmarkSuite(); "
            "print(json.dumps({\"ok\": r.allPassed, "
            "\"rss\": r.maxOsPeakRssBytes}))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=projectRoot,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertIs(payload["ok"], True)
        self.assertGreater(payload["rss"], 0)
        self.assertLess(payload["rss"], RSS_LIMIT)

    def test_03_adversarial_known_answer_oracle_and_fail_closed(self):
        index, geometries, config, vectors, query, leafIds = _buildKnownFixture()
        rootNode = index.nodes[index.rootId]
        blockedBranch = rootNode.children[1]
        blockedIds = set(index.nodes[blockedBranch].leafIds)
        scores = vectors @ query
        self.assertGreater(float(scores[4]), float(scores[0]))
        self.assertGreater(float(scores[4]), float(scores[2]))
        self.assertIn(leafIds[4], blockedIds)

        def allowExceptBlocked(q, nodeId):
            return nodeId != blockedBranch

        result = runHardGatePrunedSearch(
            queryVec=query,
            index=index,
            geometries=geometries,
            obstacleFn=allowExceptBlocked,
            cfg=config,
        )
        expected = independentBruteForceTopK(query, index, allowExceptBlocked, topK=3)
        selected = result.searchResult.selectedLeafIds
        self.assertEqual(selected, expected)
        self.assertTrue(set(selected).isdisjoint(blockedIds))

        def unknown(q, nodeId):
            return "UNKNOWN" if nodeId == blockedBranch else True

        def nan(q, nodeId):
            return float("nan") if nodeId == blockedBranch else True

        def raising(q, nodeId):
            if nodeId == blockedBranch:
                raise RuntimeError("adversarial obstacle failure")
            return True

        for label, gate in (("unknown", unknown), ("nan", nan), ("raise", raising)):
            with self.subTest(gate=label):
                outcome = runHardGatePrunedSearch(
                    queryVec=query,
                    index=index,
                    geometries=geometries,
                    obstacleFn=gate,
                    cfg=config,
                )
                self.assertIs(outcome.stageAFailClosed, True)
                self.assertIs(outcome.stageCFailClosed, True)

    def test_04_zero_llm_and_zero_user_data_policy_scan(self):
        source = inspect.getsource(benchmarkV2)
        for token in ("openai", "anthropic", "urllib.request", "http://"):
            self.assertNotIn(token, source)
        with self.assertRaises(ValueError):
            runV2BenchmarkSuite(dim=0, leafCounts=(3,))
        with self.assertRaises(ValueError):
            runV2BenchmarkSuite(dim=DIM, leafCounts=(3, 0))


if __name__ == "__main__":
    unittest.main()
