# GRAIL (Gravity Regressive Aligned Intra-RAG Layer)

Lightweight cross-domain retrieval and 3-stage guardrailed routing engine combining a **Static Primary Catalog (`R'_1`)**, **Flammable Notice Feed (`R'_2`)** with deterministic Hard-Gate filtering, and **Model C (`MidLand`) Regressive Gravity Vector Alignment** in `< 250 MB` RAM without model fine-tuning.

## 3-Command Quick Start

```bash
pip install -e .
grail demo
grail init --from-examples --offline && grail serve --offline
```

## Set Up with Any AI Agent

Copy-paste this prompt into your AI coding agent:

> Read `AGENTS.md` and `config/schemas/` first. Ask me the 3 intake questions (mode/provider, source data, domain guardrails), then configure `.env` and `config/domainRules.json` without printing secret values. Convert and validate my datasets with `grail validate`, run `grail init`, and loop `grail doctor --json` until it reports `ok: true` and an empty `remediation` list. Finish with `grail demo --json` and `grail bench --v2 --json`.

## Architecture Overview

1. **Zero-LLM Hard Gate (`hardFilterEngine.py`)**: Enforces 5-priority deterministic filtering on dynamic notices (`valid_from <= today <= deadline`, negative keywords, eligibility age tracks, target region match + unclear-region flagging, and product-line electric exemptions) plus Stage-B index sanitization.
2. **Dimensional Mapper (`dimensionalMapper.py`)**: Field-weighted vector composition (`0.40 / 0.35 / 0.25` with missing-field renormalization), per-corpus float64 mean centering, float32 L2 normalization, and crash-consistent `.npz` + SQLite `snapshot_manifest` swaps.
3. **Model C `MidLand` & Doggo 5-Mode Retriever (`middleSpaceEngine.py`)**: Clipped gravity-weighted regressive projection ($\alpha = 0.50$, $\theta_{s2} = 0.24$) with 5 retrieval modes (`single_rag`, `merged_rag`, `bm25`, `rrf`, `midland`), peak-normalized query-time resonance, hybrid R1 lexical rescue, and zero dead-zone total-function 3-way routing.
4. **3-Stage Guardrails & OpenAI-Format Server (`leadChatRouter.py`, `apiServer.py`)**: Stage-A input blocking (eligibility conflicts, prompt/SQL/SSRF/path-traversal injection, prohibited claims), externalized domain rules in `config/domainRules.json`, single-call grounded generation, Stage-C URL/phone/claim output verification with deterministic Safe Static Templates, pure OpenAI `POST /v1/chat/completions`, and admin `POST /debug/retrieve`.
5. **Strict 2-Body Binary Tree `v0.2` Extension (`src/intraRag/v2/`)**: Pure semantic pointer `MidLand Dot` (`V2-01`..`V2-03`), diagonal-ellipsoid/cone `A*` (`V2-04`) with pre-enqueue fail-closed Hard-Gate pruning & provenance (`V2-05`), `N=3` Odd-BT burn-isolated pilot (`V2-06`), `N=4` balanced expansion (`V2-07`), independent `N=3,4,5,7` `D=4096` benchmark (`V2-08`, `VmHWM < 50 MB`), calibrated `OddBtRouter` (`V2-09`: `thetaOod=0.36`, `grantIntentHints`, budget Hard-Gate, branch-balanced top-K), plus `TD-01` `.bak.npz` atomic swap rollback and `TD-02` baseline spec (`doc/technicalReportV02.md`).

## CLI Commands

- `grail demo [--dim <n>] [--json]`; zero-network v0.2 Odd-BT showcase.
- `grail validate --file <path> --kind <r1|r2|r3_pricing|domainRules> [--json]`; validate a JSON file against its schema.
- `grail init [--from-examples | --r1 <path> --r2 <path> [--r3 <path>]] [--offline | --live] [--dim <n>] [--today YYYY-MM-DD] [--work-dir <dir>] [--json]`; build SQLite and `.npz` snapshot artifacts.
- `grail doctor [--json] [--work-dir <dir>]`; inspect environment, configuration, schemas, and active snapshot with remediation steps.
- `grail serve [--host 127.0.0.1] [--port 8000] [--offline] [--work-dir <dir>]`; serve the OpenAI-compatible HTTP API.
- `grail bench [--v2 | --v1-offline] [--dim <n>] [--json]`; run the deterministic benchmark suite.

## Offline Verification

```bash
[ -f .env ] || cp .env.example .env && chmod 600 .env
python3 -m unittest discover -s tests -v
grail bench --v1-offline
```
Sample fixtures include static catalog (`examples/demo_r1.json`), notice feed (`examples/demo_r2.json`), and synthetic `R'_3` pricing (`examples/demo_r3_pricing.json`).

## Domain Customization

Edit `config/domainRules.json` (or set `GRAIL_DOMAIN_RULES_PATH`) to configure organization branding, contact phone allowlist, target/non-target regions, product-line hints, grant-intent hints, and Stage-A/B/C prohibited patterns without modifying core retrieval math.

## License

GNU Affero General Public License v3.0 (AGPL-3.0-only) — see `LICENSE`.
