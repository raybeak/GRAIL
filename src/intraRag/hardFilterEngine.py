"""Deterministic Stage-B sanitization and 5-priority Hard Gate engine."""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import re
from typing import Any

from intraRag.domainRules import buildKeywordRegex, loadDomainRules

_RULES = loadDomainRules()

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]+")
NORMALIZE_STRIP_RE = re.compile(r"[\s\-_.,·/()\[\]<>\"'!?~:;@#$%^&*+=|\\`]+")

STAGE_B_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = _RULES.stageBForbiddenPatterns
NEGATIVE_KEYWORD_RULES: tuple[str, ...] = _RULES.hardGateBanKeywords
TARGET_REGIONS: tuple[str, ...] = _RULES.targetRegions
NON_TARGET_REGION_LABELS: tuple[str, ...] = _RULES.nonTargetRegions
STARTUP_TRACK_RE = buildKeywordRegex(_RULES.startupTrackPatterns)

BRACKET_REGION_RE = re.compile(r"\[([^\]]+)\]")
if NON_TARGET_REGION_LABELS:
    _regionAlt = "|".join(re.escape(r) for r in NON_TARGET_REGION_LABELS)
    EXPLICIT_REGION_RESTRICTION_RE: re.Pattern[str] | None = re.compile(
        rf"({_regionAlt})\s*(?:only|restricted|exclusive|resident|관내|전용|소재)",
        re.IGNORECASE,
    )
else:
    EXPLICIT_REGION_RESTRICTION_RE = None

ELECTRIC_MANDATORY_TOKENS: tuple[str, ...] = _RULES.electricMandatoryTokens
EXPLICIT_ELECTRIC_EXEMPT_TOKENS: tuple[str, ...] = _RULES.explicitElectricExemptTokens


@dataclass(frozen=True)
class HardGateResult:
    """Result of deterministic Hard Gate evaluation for a single R'_2 grant."""

    passed: bool
    reason: str
    negativeFlags: tuple[str, ...]
    regionUnclear: bool


def normalizeForRuleCheck(text: str) -> str:
    """Normalize text by removing whitespace, zero-width chars, and punctuation."""
    cleaned = ZERO_WIDTH_RE.sub("", text or "")
    return NORMALIZE_STRIP_RE.sub("", cleaned).lower()


def findStageBViolations(text: str) -> list[str]:
    """Return canonical labels of forbidden Stage-B patterns found in text."""
    norm = normalizeForRuleCheck(text)
    hits: list[str] = []
    for label, token in STAGE_B_FORBIDDEN_PATTERNS:
        if token in norm and label not in hits:
            hits.append(label)
    return hits


def sanitizeIndexedText(text: str) -> tuple[str, list[str]]:
    """Detect Stage-B forbidden patterns and strip sentences containing them."""
    violations = findStageBViolations(text)
    if not violations:
        return (text, [])

    sentences = re.split(r"(?<=[.!?。\n])\s*", text)
    kept: list[str] = []
    for sent in sentences:
        if sent and not findStageBViolations(sent):
            kept.append(sent)
    return (" ".join(kept).strip(), violations)


def sanitizeRecordStageB(record: dict[str, Any]) -> tuple[dict[str, Any], list[str], bool]:
    """Sanitize prose fields and scan remaining indexed fields/metadata for Stage-B bans."""
    updated = dict(record)
    allViolations: set[str] = set()
    quarantine = False

    for proseField in ("title", "support_text", "target_text"):
        cleaned, hits = sanitizeIndexedText(str(updated.get(proseField) or ""))
        updated[proseField] = cleaned
        allViolations.update(hits)

    for strictField in ("agency", "exc_agency", "category_large", "category_mid", "hashtags", "region"):
        hits = findStageBViolations(str(updated.get(strictField) or ""))
        if hits:
            allViolations.update(hits)
            quarantine = True

    metaJsonStr = json.dumps(updated.get("metadata_json") or {}, ensure_ascii=False)
    metaHits = findStageBViolations(metaJsonStr)
    if metaHits:
        allViolations.update(metaHits)
        quarantine = True

    if not str(updated.get("title") or "").strip() or not str(updated.get("support_text") or "").strip():
        quarantine = True

    return (updated, sorted(allViolations), quarantine)


def _hasExplicitNonTargetRegionRestriction(region: str, combinedRaw: str) -> bool:
    targetNorms = tuple(normalizeForRuleCheck(r) for r in TARGET_REGIONS if normalizeForRuleCheck(r))
    regNorm = normalizeForRuleCheck(region)
    if regNorm and regNorm not in {"unclear", "unknown", "none", "불명확", "미상"}:
        if not any(ok in regNorm for ok in targetNorms):
            for other in NON_TARGET_REGION_LABELS:
                if normalizeForRuleCheck(other) in regNorm:
                    return True

    for match in BRACKET_REGION_RE.finditer(combinedRaw):
        bracketText = normalizeForRuleCheck(match.group(1))
        if any(ok in bracketText for ok in targetNorms):
            continue
        for other in NON_TARGET_REGION_LABELS:
            otherNorm = normalizeForRuleCheck(other)
            if otherNorm == bracketText or bracketText.startswith(otherNorm):
                return True

    if EXPLICIT_REGION_RESTRICTION_RE is not None and EXPLICIT_REGION_RESTRICTION_RE.search(combinedRaw):
        return True

    return False


def evaluateGrantHardGate(
    record: dict[str, Any],
    todayKst: datetime.date,
    productLine: str | None = None,
) -> HardGateResult:
    """Evaluate strict P1-P5 Hard Gate rules for an R'_2 grant notice."""
    validFromRaw = str(record.get("valid_from") or "").strip()
    deadlineRaw = str(record.get("deadline") or "").strip()
    if not ISO_DATE_RE.match(validFromRaw) or not ISO_DATE_RE.match(deadlineRaw):
        return HardGateResult(
            passed=False,
            reason="P1_INVALID_OR_MISSING_DATE",
            negativeFlags=(),
            regionUnclear=False,
        )

    try:
        validFrom = datetime.date.fromisoformat(validFromRaw)
        deadline = datetime.date.fromisoformat(deadlineRaw)
    except ValueError:
        return HardGateResult(
            passed=False,
            reason="P1_INVALID_OR_MISSING_DATE",
            negativeFlags=(),
            regionUnclear=False,
        )

    if validFrom > deadline:
        return HardGateResult(
            passed=False,
            reason="P1_INVERTED_DATE_RANGE",
            negativeFlags=(),
            regionUnclear=False,
        )
    if not (validFrom <= todayKst <= deadline):
        return HardGateResult(
            passed=False,
            reason="P1_OUTSIDE_DATE_WINDOW",
            negativeFlags=(),
            regionUnclear=False,
        )

    combinedRaw = " ".join(
        str(record.get(k) or "")
        for k in ("title", "agency", "exc_agency", "region", "support_text", "target_text", "hashtags")
    )
    combinedNorm = normalizeForRuleCheck(combinedRaw)

    negHits = tuple(
        kw for kw in NEGATIVE_KEYWORD_RULES if normalizeForRuleCheck(kw) in combinedNorm
    )
    if negHits:
        return HardGateResult(
            passed=False,
            reason="P2_NEGATIVE_KEYWORD",
            negativeFlags=negHits,
            regionUnclear=False,
        )

    if STARTUP_TRACK_RE is not None:
        startupMatches = tuple(dict.fromkeys(STARTUP_TRACK_RE.findall(combinedRaw)))
        if startupMatches:
            return HardGateResult(
                passed=False,
                reason="P3_STARTUP_TRACK_MISMATCH",
                negativeFlags=startupMatches,
                regionUnclear=False,
            )

    region = str(record.get("region") or "").strip()
    if _hasExplicitNonTargetRegionRestriction(region, combinedRaw):
        return HardGateResult(
            passed=False,
            reason="P4_REGION_MISMATCH",
            negativeFlags=(),
            regionUnclear=False,
        )

    regionNorm = normalizeForRuleCheck(region)
    targetNorms = tuple(normalizeForRuleCheck(r) for r in TARGET_REGIONS if normalizeForRuleCheck(r))
    regionUnclear = not any(ok in regionNorm for ok in targetNorms)

    if productLine == "LINE_A":
        hasExplicitExempt = any(tok in combinedNorm for tok in EXPLICIT_ELECTRIC_EXEMPT_TOKENS)
        hasElectricMandatory = any(tok in combinedNorm for tok in ELECTRIC_MANDATORY_TOKENS)
        if hasElectricMandatory and not hasExplicitExempt:
            return HardGateResult(
                passed=False,
                reason="P5_LINE_A_ELECTRIC_INELIGIBLE",
                negativeFlags=(),
                regionUnclear=regionUnclear,
            )

    return HardGateResult(
        passed=True,
        reason="PASS",
        negativeFlags=(),
        regionUnclear=regionUnclear,
    )
