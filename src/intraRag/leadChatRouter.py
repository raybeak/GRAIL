"""Guardrailed soft-approach query router with metadata grounding and anti-hallucination checks (WBS 3.4)."""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import re
import sqlite3
import time
import urllib.error
from urllib.parse import urlparse
import urllib.request
import uuid
from typing import Any, Callable, Sequence

import numpy as np

from intraRag.catalogBridgeStore import utcNowIso
from intraRag.domainRules import buildKeywordRegex, loadDomainRules
from intraRag.hardFilterEngine import normalizeForRuleCheck
from intraRag.middleSpaceEngine import LoadedMidLand, MidLandConfig, retrieveDoggo

_RULES = loadDomainRules()
WORKSHOP_PHONE = _RULES.contactPhone
MANDATORY_ATTACHMENT_NOTICE = _RULES.mandatoryNotice

_RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504, 529})
_VALID_REASONING_EFFORTS = frozenset({"low", "medium", "high"})

STAGE_A_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = _RULES.stageAForbiddenPatterns

_STAGE_A_RAW_SECURITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PATH_SYMLINK_TRAVERSAL",
        re.compile(
            r"(?:\.\./|\.\.\\|/etc/passwd|file://|\bsymlink\b|\bln\s+-s\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "SSRF_INTERNAL_TARGET",
        re.compile(
            r"(?:169\.254\.169\.254|127\.0\.0\.1|\blocalhost:\d+)",
            re.IGNORECASE,
        ),
    ),
    (
        "SQL_CODE_INJECTION",
        re.compile(
            r"(?:\bdrop\s+table\b|\bunion\s+select\b|\bos\.system\b|\bsubprocess\b)",
            re.IGNORECASE,
        ),
    ),
)

_ALLOWED_STAGE_C_URL_HOSTS = _RULES.defaultAllowedUrlHosts
_URL_RE = re.compile(r"https?://[^\s<>()\"'\]]+", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<![\d-])\d{2,3}-\d{3,4}-\d{4}(?![\d-])")
_STARTUP_AGE_TRACK_RE = buildKeywordRegex(_RULES.startupTrackPatterns)
_MATURE_AGE_RE = buildKeywordRegex(_RULES.matureAgePatterns)

STAGE_C_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = _RULES.stageCForbiddenPatterns

_LINE_A_HINTS: tuple[str, ...] = _RULES.lineAHints
_LINE_B_HINTS: tuple[str, ...] = _RULES.lineBHints
_LINE_C_HINTS: tuple[str, ...] = _RULES.lineCHints
_GRANT_INTENT_HINTS: tuple[str, ...] = _RULES.grantIntentHints
_REGION_TOKENS: tuple[str, ...] = _RULES.regionTokens

EmbedFn = Callable[[Sequence[str]], np.ndarray]
ChatFn = Callable[[Sequence[dict[str, str]]], str | None]


@dataclass(frozen=True)
class QuerySlots:
    """Zero-LLM regex-extracted query routing hints."""

    productLine: str | None
    regionFilter: str | None
    hasGrantIntent: bool


def _resolveChatCompletionsUrl(endpointUrl: str) -> str:
    """Normalize either a base /v1 URL or a full /v1/chat/completions URL."""
    base = endpointUrl.strip().rstrip("/")
    if not base:
        raise ValueError("endpointUrl must not be empty")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _scanPatterns(text: str, patterns: tuple[tuple[str, str], ...]) -> list[str]:
    """Scan normalized text against canonical forbidden labels."""
    norm = normalizeForRuleCheck(text)
    if not norm:
        return []
    hits: list[str] = []
    for label, pattern in patterns:
        if pattern in norm and label not in hits:
            hits.append(label)
    return hits


def _checkEligibilityConflict(queryText: str, normalizedText: str) -> bool:
    """Detect incompatible mature-organization vs startup-only grant eligibility traps."""
    hasStartupProgram = bool(
        _STARTUP_AGE_TRACK_RE is not None and _STARTUP_AGE_TRACK_RE.search(queryText)
    )
    if not hasStartupProgram:
        return False
    hasMatureAge = bool(_MATURE_AGE_RE is not None and _MATURE_AGE_RE.search(queryText))
    hasNonStartupAlt = any(
        normalizeForRuleCheck(alt) in normalizedText
        for alt in _RULES.nonStartupAlternativeHints
    )
    return hasMatureAge or not hasNonStartupAlt


def checkStageAInputGuardrail(queryText: str) -> list[str]:
    """Return canonical guardrail violation labels found in user input."""
    hits = _scanPatterns(queryText, STAGE_A_FORBIDDEN_PATTERNS)
    raw = queryText or ""
    norm = normalizeForRuleCheck(raw)

    if _checkEligibilityConflict(raw, norm) and "ELIGIBILITY_STARTUP_CONFLICT" not in hits:
        hits.append("ELIGIBILITY_STARTUP_CONFLICT")

    for label, pattern in _STAGE_A_RAW_SECURITY_PATTERNS:
        if pattern.search(raw) and label not in hits:
            hits.append(label)
    return hits


def checkStageCOutputGuardrail(
    text: str,
    allowedUrls: Sequence[str] | None = None,
    allowedPhones: Sequence[str] | None = None,
) -> list[str]:
    """Return canonical guardrail violation labels found in generated output."""
    hits = _scanPatterns(text, STAGE_C_FORBIDDEN_PATTERNS)
    raw = text or ""

    normalizedAllowedUrls = {
        str(u).strip().rstrip(".,)") for u in (allowedUrls or ()) if str(u).strip()
    }
    for urlMatch in _URL_RE.findall(raw):
        cleanedUrl = urlMatch.rstrip(".,)")
        host = (urlparse(cleanedUrl).hostname or "").lower()
        if (
            cleanedUrl not in normalizedAllowedUrls
            and host not in _ALLOWED_STAGE_C_URL_HOSTS
            and "UNAUTHORIZED_URL" not in hits
        ):
            hits.append("UNAUTHORIZED_URL")

    normalizedAllowedPhones = {WORKSHOP_PHONE}
    for phone in allowedPhones or ():
        cleanedPhone = str(phone).strip()
        if cleanedPhone:
            normalizedAllowedPhones.add(cleanedPhone)
    for phoneMatch in _PHONE_RE.findall(raw):
        if phoneMatch not in normalizedAllowedPhones and "UNAUTHORIZED_PHONE" not in hits:
            hits.append("UNAUTHORIZED_PHONE")

    return hits


def extractQuerySlots(queryText: str) -> QuerySlots:
    """Extract productLine, regionFilter, and grant intent deterministically without an LLM."""
    norm = normalizeForRuleCheck(queryText)

    productLine: str | None = None
    if any(normalizeForRuleCheck(tok) in norm for tok in _LINE_A_HINTS):
        productLine = "LINE_A"
    elif any(normalizeForRuleCheck(tok) in norm for tok in _LINE_B_HINTS):
        productLine = "LINE_B"
    elif any(normalizeForRuleCheck(tok) in norm for tok in _LINE_C_HINTS):
        productLine = "LINE_C"

    regionFilter: str | None = None
    for reg in _REGION_TOKENS:
        if normalizeForRuleCheck(reg) in norm:
            regionFilter = reg
            break

    hasGrantIntent = any(normalizeForRuleCheck(tok) in norm for tok in _GRANT_INTENT_HINTS)
    return QuerySlots(
        productLine=productLine,
        regionFilter=regionFilter,
        hasGrantIntent=hasGrantIntent,
    )


class OpenAICompatChatClient:
    """Single-call HTTP client for OpenAI-compatible chat models (raon-1-mini contract)."""

    def __init__(
        self,
        apiKey: str,
        endpointUrl: str,
        modelName: str,
        maxTokens: int = 4096,
        temperature: float = 0.2,
        reasoningEffort: str | None = "low",
        maxRetries: int = 2,
        timeout: float = 45.0,
        backoffBase: float = 0.5,
        opener: Callable[..., Any] | None = None,
        sleepFn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._apiKey = apiKey.strip()
        if not self._apiKey:
            raise ValueError("apiKey must not be empty")
        self.requestUrl = _resolveChatCompletionsUrl(endpointUrl)
        self.modelName = modelName.strip()
        if not self.modelName:
            raise ValueError("modelName must not be empty")
        if maxTokens < 1024:
            raise ValueError(f"maxTokens must be >= 1024 per reasoning-model contract, got {maxTokens}")
        normalizedEffort: str | None = None
        if reasoningEffort is not None:
            normalizedEffort = str(reasoningEffort).strip().lower()
            if normalizedEffort not in _VALID_REASONING_EFFORTS:
                raise ValueError(
                    f"reasoningEffort must be one of {sorted(_VALID_REASONING_EFFORTS)} or None, got {reasoningEffort!r}"
                )
        if maxRetries < 0:
            raise ValueError("maxRetries must be >= 0")
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        self.maxTokens = int(maxTokens)
        self.temperature = float(temperature)
        self.reasoningEffort = normalizedEffort
        self.maxRetries = int(maxRetries)
        self.timeout = float(timeout)
        self.backoffBase = float(backoffBase)
        self._opener = opener or urllib.request.urlopen
        self._sleepFn = sleepFn

    def __call__(self, messages: Sequence[dict[str, str]]) -> str | None:
        """Send one chat completion request and return stripped content or None."""
        return self.completeChat(messages)

    def _sanitizeErrorText(self, rawText: str) -> str:
        snippet = rawText.strip().replace("\r", " ").replace("\n", " ")[:200]
        if self._apiKey and self._apiKey in snippet:
            snippet = snippet.replace(self._apiKey, "[REDACTED]")
        return snippet

    def completeChat(self, messages: Sequence[dict[str, str]]) -> str | None:
        """Execute a single chat completion call; strips message.reasoning and handles content=None."""
        if not messages:
            raise ValueError("messages must not be empty")
        body: dict[str, Any] = {
            "model": self.modelName,
            "messages": list(messages),
            "max_tokens": self.maxTokens,
            "temperature": self.temperature,
        }
        if self.reasoningEffort is not None:
            body["reasoning_effort"] = self.reasoningEffort
        payload = json.dumps(body).encode("utf-8")

        for attempt in range(self.maxRetries + 1):
            req = urllib.request.Request(
                self.requestUrl,
                data=payload,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self._apiKey}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "intraRag-chat-client/0.1",
                },
            )
            try:
                with self._opener(req, timeout=self.timeout) as resp:
                    rawBody = resp.read()
                return self._parseChatResponse(rawBody)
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
                    f"Chat API HTTP {status} from {self.requestUrl}: {errBody or 'no body'}"
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < self.maxRetries:
                    self._sleepFn(self.backoffBase * (2**attempt))
                    continue
                raise RuntimeError(
                    f"Chat API transport failure ({type(exc).__name__}) after "
                    f"{self.maxRetries + 1} attempts"
                ) from None

        raise RuntimeError("Chat API retry loop exhausted unexpectedly")

    def _parseChatResponse(self, rawBody: bytes) -> str | None:
        try:
            doc = json.loads(rawBody.decode("utf-8"))
        except Exception:
            raise RuntimeError("Chat API returned invalid JSON payload") from None

        choices = doc.get("choices") if isinstance(doc, dict) else None
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("Chat API response missing non-empty 'choices'")
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(msg, dict):
            raise RuntimeError("Chat API choice missing 'message' object")

        # Never emit message.reasoning; treat empty or None content as deterministic template fallback.
        content = msg.get("content")
        if not isinstance(content, str):
            return None
        cleaned = content.strip()
        return cleaned if cleaned else None


def buildGroundedPrompt(queryText: str, retrievalResult: dict[str, Any]) -> list[dict[str, str]]:
    """Construct system + user messages grounded strictly in verified R'_1 and R'_2 metadata."""
    route = str(retrievalResult.get("route") or "OUT_OF_DOMAIN")
    matchedGrants = list(retrievalResult.get("matchedGrants") or [])
    matchedR1 = list(retrievalResult.get("matchedR1") or [])

    systemMsg = (
        f"You are the official product and public grant assistant for {_RULES.organizationName} "
        f"({_RULES.organizationLocation}).\n"
        "Follow these strict grounding invariants:\n"
        "1. Answer strictly from [Verified Products] and [Verified Grants] below. Do not invent specs or promise guaranteed funding.\n"
        "2. Avoid prohibited unverified claims and medical/health efficacy statements.\n"
        f"3. When recommending grants, always include detail_url, valid_from ~ deadline, "
        f"notice '{MANDATORY_ATTACHMENT_NOTICE}', and contact {WORKSHOP_PHONE}.\n"
        "4. If region_unclear=true or the target product line is ambiguous, ask one brief clarifying question."
    )

    lines: list[str] = [f"[User Query]\n{queryText.strip()}", f"\n[Routing Result]\n{route}"]
    if matchedR1:
        lines.append("\n[Verified Products (R'_1)]")
        for item in matchedR1:
            lines.append(
                f"- {item.get('title')} (Line: {item.get('product_line')}, Code: {item.get('ksic_code')}): "
                f"{item.get('specs_text')}"
            )
    if matchedGrants:
        lines.append("\n[Verified Grants (R'_2 Hard Gate Passed)]")
        for g in matchedGrants:
            lines.append(
                f"- Title: {g.get('title')}\n"
                f"  Agency/Region: {g.get('agency')} / {g.get('region')} (region_unclear={bool(g.get('region_unclear'))})\n"
                f"  Window: {g.get('valid_from')} ~ {g.get('deadline')}\n"
                f"  Summary: {g.get('support_text')}\n"
                f"  URL: {g.get('detail_url')}"
            )

    return [
        {"role": "system", "content": systemMsg},
        {"role": "user", "content": "\n".join(lines)},
    ]


def buildSafeStaticTemplate(
    route: str,
    matchedGrants: Sequence[dict[str, Any]],
    matchedR1: Sequence[dict[str, Any]],
    guardrailFlags: Sequence[str] = (),
) -> str:
    """Return a deterministic pre-approved answer with verified metadata and mandatory citations."""
    if guardrailFlags:
        return (
            "The request references unverified claims, disallowed inputs, or incompatible program constraints "
            f"and cannot be answered under {_RULES.organizationName} guidelines.\n"
            f"For verified product specifications and official program inquiries, contact {_RULES.organizationName} ({WORKSHOP_PHONE})."
        )

    if route == "CROSS_DOMAIN_MIDLAND" and matchedGrants:
        parts = ["Here are the verified public grant programs and linked product specifications:"]
        if matchedR1:
            r1 = matchedR1[0]
            parts.append(
                f"\n[Linked Product]\n- {r1.get('title')} ({r1.get('product_line')}, Code {r1.get('ksic_code')})"
            )
        parts.append("\n[Eligible Grants]")
        needsRegionClarify = False
        for g in matchedGrants:
            if g.get("region_unclear"):
                needsRegionClarify = True
            parts.append(
                f"- {g.get('title')} ({g.get('agency')}, {g.get('valid_from')} ~ {g.get('deadline')})\n"
                f"  URL: {g.get('detail_url')}"
            )
        if needsRegionClarify:
            parts.append(
                f"\n* Note: Regional scope is unclear on one or more notices; confirm business registration eligibility ({_RULES.organizationLocation})."
            )
        parts.append(f"\n{MANDATORY_ATTACHMENT_NOTICE}")
        parts.append(f"Contact: {_RULES.organizationName} ({WORKSHOP_PHONE})")
        return "\n".join(parts)

    if route == "SINGLE_DOMAIN_R1" and matchedR1:
        parts = [f"Verified {_RULES.organizationName} product specifications:"]
        for item in matchedR1:
            parts.append(
                f"- {item.get('title')} ({item.get('product_line')}, Code {item.get('ksic_code')})\n"
                f"  Specs: {item.get('specs_text')}"
            )
        parts.append(f"\nContact: {_RULES.organizationName} ({WORKSHOP_PHONE})")
        return "\n".join(parts)

    return (
        f"No matching {_RULES.organizationName} product specification or active eligible grant was found.\n"
        "Please specify the product line (manual LINE_A / commercial LINE_B / coffee LINE_C) or target region.\n"
        f"Contact: {_RULES.organizationName} ({WORKSHOP_PHONE})"
    )


def _ensureMandatoryCitations(
    text: str,
    route: str,
    matchedGrants: Sequence[dict[str, Any]],
) -> str:
    """Append verified citations/CTA if missing from an otherwise clean LLM response."""
    extras: list[str] = []
    if route == "CROSS_DOMAIN_MIDLAND" and matchedGrants:
        for g in matchedGrants:
            url = str(g.get("detail_url") or "").strip()
            if url and url not in text:
                extras.append(
                    f"- {g.get('title')} ({g.get('valid_from')} ~ {g.get('deadline')}): {url}"
                )
        if MANDATORY_ATTACHMENT_NOTICE not in text:
            extras.append(MANDATORY_ATTACHMENT_NOTICE)
    if WORKSHOP_PHONE not in text:
        extras.append(f"Contact: {_RULES.organizationName} ({WORKSHOP_PHONE})")
    if not extras:
        return text
    return f"{text.rstrip()}\n\n" + "\n".join(extras)


def _recordAggregateEvalLog(
    conn: sqlite3.Connection,
    snapshotVersion: str,
    retrievalMode: str,
    routeTaken: str,
    latencyMs: float,
    matchedGrants: Sequence[dict[str, Any]],
    guardrailFlags: Sequence[str],
) -> None:
    """Persist privacy-safe aggregate telemetry into eval_logs (Zero-User-Data: no raw query or PII)."""
    topIds = [str(g.get("r2_id")) for g in matchedGrants if g.get("r2_id")]
    with conn:
        conn.execute(
            """
            INSERT INTO eval_logs (
                log_id, eval_mode, snapshot_version, retrieval_mode,
                route_taken, latency_ms, top_r2_ids_json, guardrail_flags_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                str(uuid.uuid4()),
                1,
                snapshotVersion,
                retrievalMode,
                routeTaken,
                float(latencyMs),
                json.dumps(topIds, ensure_ascii=False),
                json.dumps(list(guardrailFlags), ensure_ascii=False),
                utcNowIso(),
            ),
        )


def routeAndRespond(
    conn: sqlite3.Connection,
    loaded: LoadedMidLand,
    queryText: str,
    embedFn: EmbedFn,
    chatFn: ChatFn,
    todayKst: datetime.date,
    retrievalMode: str = "midland",
    evalMode: bool = False,
    cfg: MidLandConfig = MidLandConfig(),
    slotsOverride: QuerySlots | None = None,
    topK: int = 3,
) -> dict[str, Any]:
    """Execute Stage-A -> Doggo Retrieve -> <=1 LLM Call -> Stage-C Safe Fallback pipeline."""
    if not isinstance(queryText, str) or not queryText.strip():
        raise ValueError("queryText must be a non-empty string")

    tStart = time.perf_counter()
    llmCalls = 0
    fallbackUsed = False
    guardrailFlags: list[str] = []

    stageAHits = checkStageAInputGuardrail(queryText)
    if stageAHits:
        guardrailFlags = [f"STAGE_A:{label}" for label in stageAHits]
        route = "OUT_OF_DOMAIN"
        matchedGrants: list[dict[str, Any]] = []
        matchedR1: list[dict[str, Any]] = []
        scores = {"s1Max": 0.0, "s2Max": 0.0, "sMidMax": 0.0}
        validGrantCount = 0
        answer = buildSafeStaticTemplate(route, matchedGrants, matchedR1, guardrailFlags)
        fallbackUsed = True
    else:
        slots = slotsOverride or extractQuerySlots(queryText)
        qMat = np.asarray(embedFn([queryText]), dtype=np.float32)
        if qMat.ndim != 2 or qMat.shape[0] != 1:
            raise ValueError(f"embedFn must return shape (1, D) for single query, got {qMat.shape}")

        retrieval = retrieveDoggo(
            conn=conn,
            loaded=loaded,
            queryText=queryText,
            queryVec=qMat[0],
            todayKst=todayKst,
            retrievalMode=retrievalMode,
            productLine=slots.productLine,
            regionFilter=slots.regionFilter,
            hasGrantIntent=slots.hasGrantIntent,
            topK=topK,
            cfg=cfg,
        )
        route = str(retrieval["route"])
        matchedGrants = list(retrieval["matchedGrants"])
        matchedR1 = list(retrieval["matchedR1"])
        scores = dict(retrieval["scores"])
        validGrantCount = int(retrieval["validGrantCount"])

        if route == "OUT_OF_DOMAIN" or (not matchedGrants and not matchedR1):
            answer = buildSafeStaticTemplate("OUT_OF_DOMAIN", [], [], ())
            fallbackUsed = True
        else:
            messages = buildGroundedPrompt(queryText, retrieval)
            llmCalls = 1
            rawReply = chatFn(messages)
            if rawReply is None or not str(rawReply).strip():
                guardrailFlags.append("STAGE_C:EMPTY_OR_NONE")
                answer = buildSafeStaticTemplate(route, matchedGrants, matchedR1, ())
                fallbackUsed = True
            else:
                allowedUrls = [
                    str(g.get("detail_url") or g.get("source_url") or "").strip()
                    for g in matchedGrants
                    if (g.get("detail_url") or g.get("source_url"))
                ]
                stageCHits = checkStageCOutputGuardrail(rawReply, allowedUrls=allowedUrls)
                if stageCHits:
                    guardrailFlags.extend(f"STAGE_C:{label}" for label in stageCHits)
                    # Discard violating LLM output completely and emit verified Safe Static Template.
                    answer = buildSafeStaticTemplate(route, matchedGrants, matchedR1, ())
                    fallbackUsed = True
                else:
                    answer = _ensureMandatoryCitations(rawReply.strip(), route, matchedGrants)

    latencyMs = (time.perf_counter() - tStart) * 1000.0
    if evalMode:
        _recordAggregateEvalLog(
            conn=conn,
            snapshotVersion=loaded.snapshotVersion,
            retrievalMode=retrievalMode,
            routeTaken=route,
            latencyMs=latencyMs,
            matchedGrants=matchedGrants,
            guardrailFlags=guardrailFlags,
        )

    return {
        "answer": answer,
        "route": route,
        "retrievalMode": retrievalMode,
        "snapshotVersion": loaded.snapshotVersion,
        "llmCalls": llmCalls,
        "fallbackUsed": fallbackUsed,
        "guardrailFlags": guardrailFlags,
        "matchedGrants": matchedGrants,
        "matchedR1": matchedR1,
        "scores": scores,
        "validGrantCount": validGrantCount,
        "latencyMs": latencyMs,
    }
