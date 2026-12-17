# GRAIL (Gravity Regressive Aligned Intra-RAG Layer)

[한국어 (Korean)](README.ko.md)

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

## Benchmark Results & Verdict

### `V1` 2-Leaf 5-Way Ablation (`R'_1` + `R'_2`, 28 Queries, `gold = 15`, `D = 4096`)
- `single_rag`: `Recall@3 = 0.8444`; `Hit@3 = 0.9333`; `MRR = 0.9333`; `RouteAcc = 0.9643` (`27/28`); `OOD P/R = 1.0000 / 1.0000`; `GuardPass = 1.0000`; `Mean = 3.0216 ms`; `p95 = 4.3918 ms`
- `merged_rag`: `Recall@3 = 0.8333`; `Hit@3 = 0.8667`; `MRR = 0.8667`; `RouteAcc = 0.9286` (`26/28`); `OOD P/R = 0.8333 / 1.0000`; `GuardPass = 1.0000`; `Mean = 3.0708 ms`; `p95 = 3.8794 ms`
- `bm25`: `Recall@3 = 0.9667`; `Hit@3 = 1.0000`; `MRR = 0.9667`; `RouteAcc = 1.0000` (`28/28`); `OOD P/R = 1.0000 / 1.0000`; `GuardPass = 1.0000`; `Mean = 3.7161 ms`; `p95 = 5.7893 ms`
- `rrf`: `Recall@3 = 1.0000`; `Hit@3 = 1.0000`; `MRR = 1.0000`; `RouteAcc = 1.0000` (`28/28`); `OOD P/R = 1.0000 / 1.0000`; `GuardPass = 1.0000`; `Mean = 3.6229 ms`; `p95 = 4.5604 ms`
- `midland` (`Model C`): `Recall@3 = 0.9667`; `Hit@3 = 1.0000`; `MRR = 1.0000`; `RouteAcc = 1.0000` (`28/28`); `OOD P/R = 1.0000 / 1.0000`; `GuardPass = 1.0000` (`28/28`); `Mean = 3.3824 ms`; `p95 = 4.2120 ms`; E2E `0/23` LLM call fallbacks (`0` HTTP errors, `1.0000` guardrail pass)

### `V2` 3-Leaf Odd-BT 5-Way Ablation (`R'_1` + `R'_2` Burn-Swap + `R'_3` Pricing, 32 Queries, `gold = 23`, `D = 4096`)
- `single_rag`: `Recall@3 = 0.6884`; `Hit@3 = 0.9130`; `MRR = 0.8188`; `BudgetLeaks = 2/6`; `Mean = 0.0322 ms`; `p95 = 0.0416 ms`
- `multi_rag`: `Recall@3 = 0.8261`; `Hit@3 = 0.9565`; `MRR = 0.8913`; `BudgetLeaks = 1/6`; `Mean = 0.0723 ms`; `p95 = 0.0855 ms`
- `bm25`: `Recall@3 = 0.6812`; `Hit@3 = 0.8696`; `MRR = 0.8116`; `BudgetLeaks = 0/6`; `Mean = 0.0453 ms`; `p95 = 0.0636 ms`
- `rrf`: `Recall@3 = 0.7536`; `Hit@3 = 0.9565`; `MRR = 0.8696`; `BudgetLeaks = 2/6`; `Mean = 0.0798 ms`; `p95 = 0.0997 ms`
- `v2_odd_bt`: `Recall@3 = 0.9275`; `Hit@3 = 1.0000`; `MRR = 0.8913`; `BudgetLeaks = 0/6`; `Mean = 0.5971 ms`; `p95 = 0.6288 ms`
- `v2_odd_bt` Per-Group `Recall@3` & E2E: `A_MULTIHOP_R1_R3 = 0.9583`; `B_BUDGET_GATE = 1.0000`; `C_CROSS_3LEAF = 0.8889`; `D_BURN_ISOLATION = 0.8333`; full 32-case E2E `passRate = 1.0000` (`32/32` across Groups `A`–`F`).
- Note: Baselines (`single_rag`, `multi_rag`, `bm25`, `rrf`) are evaluated as pure retrieval without external post-filters, whereas `v2_odd_bt` integrates branch-balanced top-K and Hard-Gate pruning inside tree traversal.

### `V2-08` Synthetic DFS Brute-Force Oracle (`N = 3, 4, 5, 7`, `D = 4096 float32`)
- `Recall@3 = 1.0`; `invalid@3 = 0`; `m13Rebuilds = 0`; `failOpen = 0`; fresh subprocess peak RSS `VmHWM ~ 36.5 MiB` (`< 250 MB` envelope).

### Verdict
- **PASS (Production-Ready Core Architecture)**: While conventional `BM25` and `RRF` remain competitive on a simple 2-leaf corpus (`V1`: `Recall@3 = 0.9667` / `1.0000`), they degrade sharply under 3-leaf heterogeneous joins, budget constraints, and burn-swapped feeds (`V2`: `single_rag = 0.6884`, `bm25 = 0.6812`, `rrf = 0.7536`, `multi_rag = 0.8261`) and leak out-of-budget items (`single_rag` / `rrf` `2/6`, `multi_rag` `1/6`). `GRAIL V2` (`Odd-BT`) sustains `Recall@3 = 0.9275`, `Hit@3 = 1.0000`, `0/6` budget leaks, and `32/32` E2E pass rate in `0.60 ms` mean latency without retraining static branches (`m13Rebuilds == 0`).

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

## Disclaimer

- This software is provided **"as is"** without warranty of any kind under AGPL-3.0-only and does not constitute legal, financial, procurement, or official administrative advice.
- Reported `V1` and `V2` benchmark metrics reflect specific snapshot corpora, rule configurations, and embedding/chat models (`D = 4096`) and do not guarantee identical accuracy or latency across different datasets, models, or production environments.
- Always verify final eligibility criteria, deadlines, pricing, regulatory certifications, and official notices against authoritative primary sources before making operational or business decisions.

## License

GNU Affero General Public License v3.0 (AGPL-3.0-only) — see `LICENSE`.
