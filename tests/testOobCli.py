"""Out-of-box CLI integration tests for GRAIL (OOB-06)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.request

import numpy  # noqa: F401  # Ensure NumPy is importable in the test environment.

from intraRag.cli import buildParser, main
from intraRag.config import AppConfig, loadConfig
from intraRag.leadChatRouter import OpenAICompatChatClient
from intraRag.schemaValidator import (
    SCHEMA_KINDS,
    validateJsonData,
    validateJsonFile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _runMain(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class _FakeResponse:
    def __init__(self, rawBody: bytes) -> None:
        self._rawBody = rawBody

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, excType: object, exc: object, tb: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._rawBody


class TestOobCliSetup(unittest.TestCase):
    def test_01_schema_validator_passes_repo_examples_and_rejects_malformed(self) -> None:
        self.assertEqual(
            set(SCHEMA_KINDS),
            {"r1", "r2", "r3_pricing", "domainRules"},
        )

        repoFiles = [
            (REPO_ROOT / "examples" / "demo_r1.json", "r1"),
            (REPO_ROOT / "examples" / "demo_r2.json", "r2"),
            (REPO_ROOT / "examples" / "demo_r3_pricing.json", "r3_pricing"),
            (REPO_ROOT / "config" / "domainRules.json", "domainRules"),
        ]
        for path, kind in repoFiles:
            with self.subTest(validFile=str(path), kind=kind):
                result = validateJsonFile(path, kind)
                self.assertIs(result["ok"], True, result)

        r1Data = json.loads((REPO_ROOT / "examples" / "demo_r1.json").read_text("utf-8"))
        r2Data = json.loads((REPO_ROOT / "examples" / "demo_r2.json").read_text("utf-8"))
        r3Data = json.loads(
            (REPO_ROOT / "examples" / "demo_r3_pricing.json").read_text("utf-8")
        )
        rulesData = json.loads(
            (REPO_ROOT / "config" / "domainRules.json").read_text("utf-8")
        )

        r1Missing = copy.deepcopy(r1Data)
        del r1Missing[0]["title"]

        r1Duplicate = copy.deepcopy(r1Data)
        r1Duplicate.append(copy.deepcopy(r1Duplicate[0]))

        r2Missing = copy.deepcopy(r2Data)
        del r2Missing[0]["agency"]

        r2DateOrder = copy.deepcopy(r2Data)
        r2DateOrder[0]["valid_from"] = "2027-02-01"
        r2DateOrder[0]["deadline"] = "2027-01-01"

        r2Duplicate = copy.deepcopy(r2Data)
        r2Duplicate.append(copy.deepcopy(r2Duplicate[0]))

        r3NegativePrice = copy.deepcopy(r3Data)
        r3NegativePrice["items"][0]["price_amount"] = -1

        r3BoolPrice = copy.deepcopy(r3Data)
        r3BoolPrice["items"][0]["price_amount"] = True

        r3Duplicate = copy.deepcopy(r3Data)
        r3Duplicate["items"].append(copy.deepcopy(r3Duplicate["items"][0]))

        rulesMalformed = copy.deepcopy(rulesData)
        del rulesMalformed["organizationName"]
        rulesMalformed["targetRegions"] = "SampleRegion"

        malformed = [
            ("r1", r1Missing, "r1 missing required field"),
            ("r2", r2Missing, "r2 missing required field"),
            ("r2", r2DateOrder, "r2 valid_from > deadline"),
            ("r3_pricing", r3NegativePrice, "r3 negative price_amount"),
            ("r3_pricing", r3BoolPrice, "r3 bool price_amount"),
            ("r1", r1Duplicate, "r1 duplicate r1_id"),
            ("r2", r2Duplicate, "r2 duplicate r2_id"),
            ("r3_pricing", r3Duplicate, "r3 duplicate r3_id"),
            ("domainRules", rulesMalformed, "malformed domainRules"),
        ]
        for kind, data, label in malformed:
            with self.subTest(label=label):
                result = validateJsonData(data, kind, sourceLabel=label)
                self.assertIs(result["ok"], False, result)
                self.assertTrue(result["errors"], result)
                self.assertTrue(result["remediation"], result)

        with tempfile.TemporaryDirectory() as tmp:
            tmpPath = Path(tmp)
            missingResult = validateJsonFile(tmpPath / "missing.json", "r1")
            self.assertIs(missingResult["ok"], False)
            self.assertTrue(missingResult["errors"])
            self.assertTrue(missingResult["remediation"])

            badJsonPath = tmpPath / "bad.json"
            badJsonPath.write_text("{not valid json", encoding="utf-8")
            badJsonResult = validateJsonFile(badJsonPath, "r1")
            self.assertIs(badJsonResult["ok"], False)
            self.assertTrue(badJsonResult["errors"])
            self.assertTrue(badJsonResult["remediation"])

    def test_02_cli_validate_and_doctor_redaction_on_uninitialized_workdir(self) -> None:
        code, stdout, stderr = _runMain(
            [
                "validate",
                "--file",
                "examples/demo_r1.json",
                "--kind",
                "r1",
                "--json",
            ]
        )
        self.assertEqual(code, 0, stderr)
        payload = json.loads(stdout)
        self.assertIs(payload["ok"], True, payload)

        sentinel = "sk-test-sentinel-do-not-leak"
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"AI_CHAT_API_KEY": sentinel}):
                code, stdout, stderr = _runMain(
                    ["doctor", "--json", "--work-dir", tmp]
                )
            self.assertEqual(code, 1, stdout + stderr)
            report = json.loads(stdout)
            self.assertIs(report["ok"], False, report)
            self.assertTrue(report["remediation"], report)
            self.assertTrue(
                any("init" in entry.lower() for entry in report["remediation"]),
                report["remediation"],
            )
            combined = stdout + stderr
            self.assertNotIn("organizationName", combined)
            self.assertNotIn("organizationConfigured", combined)
            self.assertNotIn(sentinel, combined)

    def test_03_cli_init_offline_idempotent_and_doctor_healthy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpPath = Path(tmp)
            initArgs = [
                "init",
                "--from-examples",
                "--offline",
                "--work-dir",
                tmp,
                "--json",
            ]
            for attempt in (1, 2):
                with self.subTest(attempt=attempt):
                    code, stdout, stderr = _runMain(initArgs)
                    self.assertEqual(code, 0, stdout + stderr)
                    payload = json.loads(stdout)
                    self.assertIs(payload["ok"], True, payload)

            dbPath = tmpPath / "data" / "processed" / "intraRag.db"
            artifactsDir = tmpPath / "data" / "artifacts"
            self.assertTrue(dbPath.is_file(), dbPath)
            self.assertTrue(
                list(artifactsDir.glob("midland_*.npz")),
                f"no midland_*.npz under {tmpPath / 'data'}",
            )

            code, stdout, stderr = _runMain(
                ["doctor", "--json", "--work-dir", tmp]
            )
            self.assertEqual(code, 0, stdout + stderr)
            report = json.loads(stdout)
            self.assertIs(report["ok"], True, report)
            self.assertEqual(report["remediation"], [])

            with mock.patch.dict(
                os.environ,
                {"AI_EMBEDDING_API_KEY": "", "AI_EMBEDDING_URL": ""},
            ):
                code, stdout, stderr = _runMain(
                    [
                        "init",
                        "--from-examples",
                        "--live",
                        "--work-dir",
                        tmp,
                        "--json",
                    ]
                )
            self.assertEqual(code, 1, stdout + stderr)
            livePayload = json.loads(stdout)
            self.assertIs(livePayload["ok"], False, livePayload)

    def test_04_cli_demo_and_bench_v2_gates(self) -> None:
        code, stdout, stderr = _runMain(["demo", "--json"])
        self.assertEqual(code, 0, stdout + stderr)
        demo = json.loads(stdout)
        self.assertIs(demo["ok"], True, demo)
        self.assertEqual(demo["burn"]["m13Rebuilds"], 0, demo["burn"])
        self.assertEqual(len(demo["scenarios"]), 4, demo["scenarios"])
        self.assertTrue(
            all(scenario["passed"] for scenario in demo["scenarios"]),
            demo["scenarios"],
        )

        code, stdout, stderr = _runMain(
            ["bench", "--v2", "--dim", "64", "--json"]
        )
        self.assertEqual(code, 0, stdout + stderr)
        bench = json.loads(stdout)
        self.assertIs(bench["allPassed"], True, bench)
        self.assertLess(bench["maxOsPeakRssBytes"], 250_000_000, bench)

    def test_05_serve_fails_fast_uninitialized_and_offline_loopback_http(self) -> None:
        with tempfile.TemporaryDirectory() as emptyTmp:
            code, stdout, stderr = _runMain(
                ["serve", "--offline", "--work-dir", emptyTmp]
            )
            self.assertEqual(code, 1, stdout + stderr)
            self.assertTrue(
                "init" in (stdout + stderr).lower(),
                stdout + stderr,
            )

        parsed = buildParser().parse_args(["serve"])
        self.assertEqual(parsed.host, "127.0.0.1")

        with tempfile.TemporaryDirectory() as tmp:
            code, stdout, stderr = _runMain(
                [
                    "init",
                    "--from-examples",
                    "--offline",
                    "--work-dir",
                    tmp,
                    "--json",
                ]
            )
            self.assertEqual(code, 0, stdout + stderr)

            env = dict(os.environ)
            srcDir = str(REPO_ROOT / "src")
            existingPythonPath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                srcDir
                if not existingPythonPath
                else srcDir + os.pathsep + existingPythonPath
            )
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "intraRag.cli",
                    "serve",
                    "--offline",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--work-dir",
                    tmp,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            lineQueue: queue.Queue[str | None] = queue.Queue()

            def _readOutput() -> None:
                assert proc.stdout is not None
                try:
                    for line in proc.stdout:
                        lineQueue.put(line)
                finally:
                    lineQueue.put(None)

            reader = threading.Thread(target=_readOutput, daemon=True)
            reader.start()

            url: str | None = None
            collected: list[str] = []
            try:
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline:
                    remaining = max(0.1, deadline - time.monotonic())
                    try:
                        line = lineQueue.get(timeout=remaining)
                    except queue.Empty:
                        break
                    if line is None:
                        break
                    collected.append(line)
                    if "listening on " in line:
                        url = line.split("listening on ", 1)[1].strip()
                        break
                self.assertIsNotNone(
                    url,
                    f"serve did not print listening URL; output={''.join(collected)}",
                )
                assert url is not None

                requestBody = json.dumps(
                    {
                        "model": "grail",
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "Handcrafted Ceramic Mortar 24 manual "
                                    "sculpted ceramic mortar 24 cm bowl"
                                ),
                            }
                        ],
                    }
                ).encode("utf-8")
                request = urllib.request.Request(
                    f"{url}/v1/chat/completions",
                    data=requestBody,
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=10) as response:
                    status = response.status
                    body = json.loads(response.read().decode("utf-8"))

                self.assertEqual(status, 200)
                self.assertEqual(body.get("object"), "chat.completion", body)
                choices = body.get("choices")
                self.assertIsInstance(choices, list, body)
                self.assertTrue(choices, body)
                message = choices[0]["message"]
                content = message["content"]
                self.assertIsInstance(content, str)
                self.assertTrue(content.strip(), body)
                self.assertIn("verified", content.lower(), body)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
                if proc.stdout is not None:
                    proc.stdout.close()
                reader.join(timeout=5)

    def test_06_custom_embedding_dim_768_and_no_reasoning_effort_provider_compat(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"EMBEDDING_DIM": "768", "REASONING_EFFORT": ""},
        ):
            cfg = loadConfig(loadDotEnv=False)
        self.assertIsInstance(cfg, AppConfig)
        self.assertEqual(cfg.embeddingDim, 768)
        self.assertIsNone(cfg.reasoningEffort)

        fakeResponse = _FakeResponse(
            json.dumps(
                {
                    "choices": [
                        {"message": {"role": "assistant", "content": "ok"}}
                    ]
                }
            ).encode("utf-8")
        )
        opener = mock.MagicMock(return_value=fakeResponse)
        client = OpenAICompatChatClient(
            apiKey="sk-test-key",
            endpointUrl="https://provider.example.invalid/v1",
            modelName="test-model",
            reasoningEffort=None,
            maxRetries=0,
            opener=opener,
        )
        reply = client([{"role": "user", "content": "ping"}])
        self.assertEqual(reply, "ok")
        self.assertEqual(opener.call_count, 1)
        request = opener.call_args.args[0]
        outgoing = json.loads(request.data.decode("utf-8"))
        self.assertNotIn("reasoning_effort", outgoing)
