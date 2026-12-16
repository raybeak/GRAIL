# `GRAIL` Out-Of-Box & AI-Assisted Setup OPORD (`COA-1`: `OOB-01` ~ `OOB-07`)

- **Date (KST)**: `2026-12-15` (Continued Execution: `2026-12-16`)
- **Commander's Intent**: Allow any GitHub user (or any AI coding agent acting for the user) to clone `GRAIL`, run `pip install -e .` + `grail demo` or follow an agent playbook with `grail doctor --json` + `grail init`, and deploy on offline synthetic data or any OpenAI-compatible / Ollama provider without touching core code.
- **Invariants**: `Strict k = 2 BT`, Zero-LLM retrieval/Hard-Gate, `< 250 MB` RSS (`VmHWM`), `EVAL_MODE=false` (`Zero-User-Data`), stdlib + `numpy` only, `0` leaks, backward-compatible `intraRag` package path (`COA-1`).

---

## `OOB-01`: Provider-Agnostic Config, Packaging & `v2` Public Exports
- **IN State**: `78/78` unittest PASS on `6299ca7`; `pyproject.toml` at `0.1.0` with no CLI script entry point; `apiServer.py` hardcodes `expectedDim=4096` and `reasoningEffort="low"`; `domainRules.py` fails if `config/domainRules.json` is outside wheel install path.
- **Internal Logic**:
  1. Add `embeddingDim: int | None` (`EMBEDDING_DIM`, `None` if unset/blank) and `reasoningEffort: str | None` (`REASONING_EFFORT`, `None` if unset/blank) to `AppConfig` and `loadConfig()` in `src/intraRag/config.py`, and document them in `.env.example` (marking regional grant connector keys explicitly optional).
  2. Update `createLiveAppState` in `src/intraRag/apiServer.py` to pass `expectedDim=cfg.embeddingDim` and `reasoningEffort=cfg.reasoningEffort`.
  3. Add an embedded default `DomainRules` fallback in `src/intraRag/domainRules.py` when `config/domainRules.json` is absent outside repo checkouts (while honoring `GRAIL_DOMAIN_RULES_PATH` strictly).
  4. Update `pyproject.toml` to `version = "0.2.0"`, add `[project.scripts] grail = "intraRag.cli:main"`, and package `config`/`examples` data if needed.
  5. Populate `src/intraRag/v2/__init__.py` with explicit `__all__` exports covering `V2-01`..`V2-09`.
  - **DO NOT**: Rename `src/intraRag/` package directories, add third-party dependencies beyond `numpy`, or change core `MidLand` math.
- **OUT State (Gate)**: `PYTHONPATH=src python3 -m unittest discover -s tests -v` -> `exit 0` (`78/78` OK); `from intraRag.v2 import OddBtPilotStore, BalancedExpansionStore, routeOddBtQuery` + blank `EMBEDDING_DIM`/`REASONING_EFFORT` smoke check -> `exit 0`.

## `OOB-02`: Machine-Readable JSON Schemas & Zero-Dep Validator
- **IN State**: `OOB-01` PASS; `examples/demo_r1.json`, `examples/demo_r2.json`, `examples/demo_r3_pricing.json`, and `config/domainRules.json` present.
- **Internal Logic**:
  1. Create `config/schemas/r1.schema.json`, `r2.schema.json`, `r3_pricing.schema.json`, and `domainRules.schema.json`.
  2. Implement stdlib-only `src/intraRag/schemaValidator.py` (`validateJsonData`, `validateJsonFile`, `SCHEMA_KINDS`) returning deterministic `{ok: bool, file: str, kind: str, errors: list[str], remediation: list[str]}` diagnostics.
  - **DO NOT**: Add `jsonschema`/`pydantic` external dependencies or fail-open on missing required fields/types.
- **OUT State (Gate)**: Validate all 4 repo JSON files -> `ok == True`; validate malformed samples -> `ok == False` with non-empty actionable `remediation` (`exit 0`).

## `OOB-03`: `grail doctor --json`, `grail init`, and `grail validate` CLI
- **IN State**: `OOB-02` PASS; `schemaValidator.py` verified.
- **Internal Logic**:
  1. Implement `src/intraRag/cli.py` (stdlib `argparse`) supporting:
     - `grail doctor [--json] [--work-dir <dir>]`: inspects Python `>=3.12`, `numpy`, `.env` presence & `0600` warning, API env readiness booleans (`configured: true/false`, NEVER printing secret values), `domainRules.json` validity, schema validity, and active SQLite + `.npz` snapshot status; outputs machine-readable JSON with `ok` and exact `remediation` steps.
     - `grail init [--from-examples | --r1 <path> --r2 <path> [--r3 <path>]] [--offline | --live] [--work-dir <dir>]`: builds SQLite DB, `r1_static.npz`, `r2_<ver>.npz`, and `midland_<ver>.npz` in one deterministic command (`--offline` uses deterministic SHA-256 unit embeddings matching `EMBEDDING_DIM or 128`).
     - `grail validate --file <path> --kind <r1|r2|r3_pricing|domainRules> [--json]`.
  - **DO NOT**: Print or log any API key/secret value, overwrite existing `.env`, or hardcode user-specific paths.
- **OUT State (Gate)**: Clean `/tmp/grailOob03` run: `grail init --from-examples --offline --work-dir /tmp/grailOob03` -> `exit 0`; `grail doctor --json --work-dir /tmp/grailOob03` -> `"ok": true` (`exit 0`).

## `OOB-04`: `grail demo`, `grail serve`, and `grail bench` Commands
- **IN State**: `OOB-03` PASS.
- **Internal Logic**:
  1. Add `grail demo [--dim 128] [--json]` executing zero-API `N=3 Odd-BT` over `examples/demo_r1/r2/r3_pricing.json` via `OddBtPilotStore` + `routeOddBtQuery` + live `burnAndSwapR2` (`m13Rebuilds == 0`) + budget Hard-Gate + OOD/Stage-A blocking.
  2. Add `grail serve [--host 127.0.0.1] [--port 8000] [--offline] [--work-dir <dir>]`: fail-fast with clear `grail init` instructions if no active snapshot exists; when ready, serve HTTP API (in `--offline` mode, wire deterministic offline embed/chat stubs for local integration checks) and print ready-to-run `curl` examples.
  3. Add `grail bench [--v2 | --v1-offline] [--dim ...]`: dispatches `runV2BenchmarkSuite` or offline `scripts/runBenchmark.py`.
  - **DO NOT**: Default `--host` to `0.0.0.0` (default strictly `127.0.0.1`), or make network calls during `grail demo` or `--offline` serve.
- **OUT State (Gate)**: `grail demo` -> `exit 0`; `grail bench --v2` -> `exit 0` (`VmHWM < 250 MB`); loopback `serve --offline` smoke test -> `exit 0`.

## `OOB-05`: Public Agent-First `AGENTS.md` & `README.md` Quick Start
- **IN State**: `OOB-04` PASS; all `grail` CLI subcommands verified.
- **Internal Logic**:
  1. Create public `AGENTS.md` giving any AI coding agent a 5-step deterministic setup playbook (ask user 3 targeted questions: provider/API vs offline, source data paths, domain guardrails -> configure `.env` + `config/domainRules.json` without printing secrets -> convert & validate data via `grail validate` against `config/schemas/` -> run `grail init` + `grail doctor --json` loop -> verify via `grail demo` / `grail serve`).
  2. Update `README.md` with a 3-line Quick Start and a copy-paste **"Set Up with Any AI Agent"** prompt box.
  - **DO NOT**: Include private org names, private phone numbers, `/home/...` paths, or credentials.
- **OUT State (Gate)**: Leak scan -> `ZERO_LEAKS_OK`; all documented CLI commands execute cleanly (`exit 0`).

## `OOB-06`: Clean-Install & OOB CLI Integration Tests (`tests/testOobCli.py`)
- **IN State**: `OOB-05` PASS.
- **Internal Logic**:
  1. Write `tests/testOobCli.py` covering `schemaValidator`, `grail validate`, `grail doctor --json`, `grail init --from-examples --offline`, `grail demo`, `grail bench --v2`, `EMBEDDING_DIM=768` / `REASONING_EFFORT=None` config & `OpenAICompatChatClient` optional `reasoning_effort` handling, and installed `grail` CLI invocation without `PYTHONPATH`.
  - **DO NOT**: Mutate user global shell configs or repo `.env`.
- **OUT State (Gate)**: `PYTHONPATH=src python3 -m unittest discover -s tests -v` -> all tests PASS (`exit 0`); clean editable install (`pip install --no-build-isolation --no-deps -e .`) -> `grail demo` runs without `PYTHONPATH` (`exit 0`).

## `OOB-07`: GitHub Actions CI & Pre-Release Gate
- **IN State**: `OOB-06` PASS.
- **Internal Logic**:
  1. Write `.github/workflows/ci.yml` (`ubuntu-latest`, Python `3.12`, editable install, `unittest discover -s tests -v`, `grail demo`, `grail init --from-examples --offline` + `grail doctor --json`, and automated zero-leak scan).
  2. Run full local parity gate across all tests, CLI commands, and leak scan.
  - **DO NOT**: Auto-commit or auto-push (`[MANUAL]` user sign-off before orphan release commit).
- **OUT State (Gate)**: Local CI parity passes (`exit 0`), `ZERO_LEAKS_OK`, Codex Red Team & Eval report delivered.
