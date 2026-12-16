<!-- 2026-12-16;2026-12-16;docs: add public agent-first setup playbook for OOB-05 -->
# GRAIL Agent-First Self-Setup Playbook

Purpose: enable any AI coding agent (Claude Code, Codex CLI, Antigravity, Cursor, Pi, etc.) to set up GRAIL cleanly for a user from a fresh clone, with no core-code edits and no leaked secrets.

## Architecture & Non-Negotiable Constraints

- Strict `k=2` Binary Tree in `src/intraRag/v2/`.
- Zero-LLM retrieval and deterministic Hard-Gate filtering; no LLM call before retrieval/guardrails.
- Memory budget: `< 250 MB` RSS (`VmHWM`).
- `EVAL_MODE=false` always (`Zero-User-Data`); never enable evaluation mode on user data.
- Zero secret printing: never print `.env` values, API keys, tokens, or credentials; never log them.
- Runtime dependencies are Python `>=3.12` and `numpy` only; prefer stdlib solutions.

## 3-Question User Intake

Ask the user these questions before configuring anything:

1. **Mode & Provider**: Offline demo/testing, OpenAI, Ollama/local OpenAI-compatible server, or custom gateway? Collect API URL plus embedding and chat model names, `EMBEDDING_DIM` (blank to auto-detect when supported), and `REASONING_EFFORT` (leave blank unless the model is a reasoning model).
2. **Source Data**: Product/catalog dataset (`R1`), optional dynamic notices/feeds (`R2`), and optional pricing/tabular SKU list (`R3`). Ask for file paths or whether to start from bundled examples.
3. **Domain Guardrails**: Allowed URL hosts, allowed contact phone(s), prohibited medical/compliance claims, and target regions for `config/domainRules.json`.

## 5-Step Deterministic Setup Sequence

### Step 1: Install and verify

```bash
pip install -e .
grail demo --json
```

Fallback without editable install:

```bash
PYTHONPATH=src python3 -m intraRag.cli demo --json
```

### Step 2: Configure environment and domain rules

```bash
cp .env.example .env && chmod 600 .env
```

Edit `.env` to set provider values (`AI_EMBEDDING_API_KEY`, `AI_EMBEDDING_URL`, `AI_CHAT_API_KEY`, `AI_CHAT_URL`, `EMBEDDING_MODEL`, `CHAT_MODEL`, `EMBEDDING_DIM`, `REASONING_EFFORT`, `EVAL_MODE=false`). Do not overwrite an existing `.env` without asking the user, and never print its contents.

Customize `config/domainRules.json` (organization name, contact phone, allowed URL hosts, target/non-target regions, product-line hints, grant-intent hints, and prohibited claim patterns), then validate:

```bash
grail validate --file config/domainRules.json --kind domainRules --json
```

### Step 3: Convert and validate user datasets

Convert user source files into schema-compliant JSON per `config/schemas/{r1,r2,r3_pricing}.schema.json`:

- `r1`: array of objects with required `r1_id`, `product_line`, `title`, `specs_text`; optional `ksic_code`, `admin_bridge_tags`, `metadata_json`.
- `r2`: array of objects with required `r2_id`, `title`, `agency`, `region`, `valid_from` (`YYYY-MM-DD`), `deadline` (`YYYY-MM-DD`), `support_text`, `target_text`; optional `hashtags`, `detail_url`, `source_api`, `metadata_json`.
- `r3_pricing`: object with required `dataset_id`, `effective_tag`, `currency`, `items`; each item requires `r3_id`, `category`, `linked_r1_id` and one of `price_amount` or `price_krw` (non-negative integer).

Validate each file and fix errors until `ok: true`:

```bash
grail validate --file path/to/r1.json --kind r1 --json
grail validate --file path/to/r2.json --kind r2 --json
grail validate --file path/to/r3_pricing.json --kind r3_pricing --json
```

### Step 4: Bootstrap artifacts and self-heal

Run initialization with user data, or use the bundled examples for an offline smoke run:

```bash
grail init --r1 path/to/r1.json --r2 path/to/r2.json --r3 path/to/r3_pricing.json --offline
# or:
grail init --from-examples --offline
```

Replace `--offline` with `--live` after provider credentials are configured. Then run:

```bash
grail doctor --json
```

Loop on `remediation` until the report has `ok: true` and `remediation == []`. Use `--work-dir <dir>` consistently if operating outside the repository root.

### Step 5: Verify and launch

```bash
grail bench --v2 --json
python3 -m unittest discover -s tests -v
grail serve --host 127.0.0.1 --port 8000 --offline
```

Drop `--offline` from `grail serve` for live provider mode. Serve binds to `127.0.0.1` by default; confirm with the user before exposing any other interface.

## Red Lines (Do Not Violate)

- Never print `.env` values, API keys, or secrets.
- Never bind `--host 0.0.0.0` silently; require explicit user confirmation.
- Never commit `.env` or `data/`.
- Never enable `EVAL_MODE=true` on unredacted user data.
