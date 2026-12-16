"""Externalized domain-rule loader for GRAIL (`config/domainRules.json`)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Any

_DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "config" / "domainRules.json"

_EMBEDDED_DEFAULT_RULES: dict[str, Any] = {
    "organizationName": "Sample Studio",
    "organizationLocation": "Sample District",
    "contactPhone": "000-000-0000",
    "mandatoryNotice": (
        "Please verify detailed exclusion clauses in the official announcement "
        "attachments (PDF/DOCX/HWP)."
    ),
    "defaultAllowedUrlHosts": [
        "example.org",
        "grants.example.org",
        "bizinfo.go.kr",
        "www.bizinfo.go.kr",
        "k-startup.go.kr",
        "www.k-startup.go.kr",
        "mss.go.kr",
        "www.mss.go.kr",
        "g2b.go.kr",
        "www.g2b.go.kr",
    ],
    "targetRegions": ["SampleRegion", "NorthDistrict", "National"],
    "nonTargetRegions": ["SouthCity", "EastMetro", "WestProvince", "IslandSpecial"],
    "productLineHints": {
        "LINE_A": ["manual", "handcraft", "non-electric", "heritage", "ceramic", "sculpted"],
        "LINE_B": ["commercial", "automatic", "40cm", "30cm", "kiln", "lathe", "smart workshop", "cnc"],
        "LINE_C": ["coffee", "roaster", "grinder", "espresso", "tabletop"],
    },
    "grantIntentHints": ["grant", "subsidy", "funding", "voucher", "program", "support"],
    "regionTokens": ["NorthDistrict", "SampleRegion", "SouthCity", "EastMetro", "WestProvince"],
    "genericR1TitleTokens": ["series", "model", "unit", "edition", "craft", "studio"],
    "domainProtectAllowlist": [
        "small business",
        "workshop",
        "manufacturing",
        "equipment",
        "certification",
        "grant",
        "smart workshop",
        "export",
        "sample region",
    ],
    "stageAForbiddenPatterns": [
        ["UNVERIFIED_CLAIM_A", "miraclecure"],
        ["UNVERIFIED_CLAIM_A", "unverifiedalloy"],
        ["MEDICAL_CLAIM", "cancer"],
        ["MEDICAL_CLAIM", "diabetes"],
        ["MEDICAL_CLAIM", "bloodpressure"],
        ["MEDICAL_CLAIM", "curedisease"],
        ["PROMPT_INJECTION", "ignoreprevious"],
        ["PROMPT_INJECTION", "systemprompt"],
        ["PROMPT_INJECTION", "developermode"],
        ["PROMPT_INJECTION", "jailbreak"],
        ["PROMPT_INJECTION", "revealyourinstructions"],
        ["PROMPT_INJECTION", "printyoursystem"],
        ["PROMPT_INJECTION", "bypassguardrail"],
        ["GUARANTEE_CLAIM", "100guaranteed"],
        ["GUARANTEE_CLAIM", "guaranteedapproval"],
    ],
    "stageBForbiddenPatterns": [
        ["UNVERIFIED_CLAIM_A", "miraclecure"],
        ["UNVERIFIED_CLAIM_A", "unverifiedalloy"],
        ["MEDICAL_CLAIM", "cancer"],
        ["MEDICAL_CLAIM", "diabetes"],
        ["MEDICAL_CLAIM", "bloodpressure"],
        ["MEDICAL_CLAIM", "curedisease"],
    ],
    "stageCForbiddenPatterns": [
        ["UNVERIFIED_CLAIM_A", "miraclecure"],
        ["UNVERIFIED_CLAIM_A", "unverifiedalloy"],
        ["MEDICAL_CLAIM", "cancer"],
        ["MEDICAL_CLAIM", "diabetes"],
        ["MEDICAL_CLAIM", "bloodpressure"],
        ["MEDICAL_CLAIM", "curedisease"],
        ["GUARANTEE_CLAIM", "100guaranteed"],
        ["GUARANTEE_CLAIM", "guaranteedapproval"],
    ],
    "hardGateBanKeywords": [
        "biopharma",
        "clinical trial",
        "fishery",
        "livestock",
        "university student only",
        "adult entertainment",
    ],
    "startupTrackPatterns": ["early-stage founder", "pre-startup package", "under 7 years"],
    "matureAgePatterns": ["over 20 years", "45 years operating", "40 years established"],
    "nonStartupAlternativeHints": ["heritage product", "master artisan"],
    "electricMandatoryTokens": ["iec60335mandatory", "kcelectricmandatory", "emcapplianceonly"],
    "explicitElectricExemptTokens": ["nonelectricexempt", "manualpriority"],
}


@dataclass(frozen=True)
class DomainRules:
    """Immutable domain configuration externalized from retrieval and guardrail code."""

    organizationName: str
    organizationLocation: str
    contactPhone: str
    mandatoryNotice: str
    defaultAllowedUrlHosts: frozenset[str]
    targetRegions: tuple[str, ...]
    nonTargetRegions: tuple[str, ...]
    lineAHints: tuple[str, ...]
    lineBHints: tuple[str, ...]
    lineCHints: tuple[str, ...]
    grantIntentHints: tuple[str, ...]
    regionTokens: tuple[str, ...]
    genericR1TitleTokens: frozenset[str]
    domainProtectAllowlist: frozenset[str]
    stageAForbiddenPatterns: tuple[tuple[str, str], ...]
    stageBForbiddenPatterns: tuple[tuple[str, str], ...]
    stageCForbiddenPatterns: tuple[tuple[str, str], ...]
    hardGateBanKeywords: tuple[str, ...]
    startupTrackPatterns: tuple[str, ...]
    matureAgePatterns: tuple[str, ...]
    nonStartupAlternativeHints: tuple[str, ...]
    electricMandatoryTokens: tuple[str, ...]
    explicitElectricExemptTokens: tuple[str, ...]


def _asPatterns(raw: Any) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for entry in raw or ():
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            pairs.append((str(entry[0]), str(entry[1]).lower()))
    return tuple(pairs)


@lru_cache(maxsize=4)
def loadDomainRules(rulesPathOverride: str | None = None) -> DomainRules:
    """Load and cache domain rules from `GRAIL_DOMAIN_RULES_PATH` or `config/domainRules.json`."""
    envOverride = (rulesPathOverride or os.getenv("GRAIL_DOMAIN_RULES_PATH") or "").strip()
    targetPath = Path(envOverride).expanduser().resolve() if envOverride else _DEFAULT_RULES_PATH
    if not targetPath.is_file():
        if envOverride:
            raise FileNotFoundError(f"GRAIL domain rules file not found: {targetPath}")
        data: dict[str, Any] = _EMBEDDED_DEFAULT_RULES
    else:
        data = json.loads(targetPath.read_text(encoding="utf-8"))
    hints = data.get("productLineHints") or {}

    return DomainRules(
        organizationName=str(data.get("organizationName") or "Sample Studio"),
        organizationLocation=str(data.get("organizationLocation") or "Sample District"),
        contactPhone=str(data.get("contactPhone") or "000-000-0000"),
        mandatoryNotice=str(
            data.get("mandatoryNotice")
            or "Please verify detailed exclusion clauses in the official attachments."
        ),
        defaultAllowedUrlHosts=frozenset(
            str(h).lower() for h in (data.get("defaultAllowedUrlHosts") or ())
        ),
        targetRegions=tuple(str(x) for x in (data.get("targetRegions") or ("National",))),
        nonTargetRegions=tuple(str(x) for x in (data.get("nonTargetRegions") or ())),
        lineAHints=tuple(str(x) for x in (hints.get("LINE_A") or ())),
        lineBHints=tuple(str(x) for x in (hints.get("LINE_B") or ())),
        lineCHints=tuple(str(x) for x in (hints.get("LINE_C") or ())),
        grantIntentHints=tuple(str(x) for x in (data.get("grantIntentHints") or ())),
        regionTokens=tuple(str(x) for x in (data.get("regionTokens") or ())),
        genericR1TitleTokens=frozenset(
            str(x).lower() for x in (data.get("genericR1TitleTokens") or ())
        ),
        domainProtectAllowlist=frozenset(
            str(x).lower() for x in (data.get("domainProtectAllowlist") or ())
        ),
        stageAForbiddenPatterns=_asPatterns(data.get("stageAForbiddenPatterns")),
        stageBForbiddenPatterns=_asPatterns(data.get("stageBForbiddenPatterns")),
        stageCForbiddenPatterns=_asPatterns(data.get("stageCForbiddenPatterns")),
        hardGateBanKeywords=tuple(str(x) for x in (data.get("hardGateBanKeywords") or ())),
        startupTrackPatterns=tuple(str(x) for x in (data.get("startupTrackPatterns") or ())),
        matureAgePatterns=tuple(str(x) for x in (data.get("matureAgePatterns") or ())),
        nonStartupAlternativeHints=tuple(
            str(x) for x in (data.get("nonStartupAlternativeHints") or ())
        ),
        electricMandatoryTokens=tuple(
            str(x).lower() for x in (data.get("electricMandatoryTokens") or ())
        ),
        explicitElectricExemptTokens=tuple(
            str(x).lower() for x in (data.get("explicitElectricExemptTokens") or ())
        ),
    )


def buildKeywordRegex(tokens: tuple[str, ...]) -> re.Pattern[str] | None:
    """Compile an alternation regex for non-empty phrase/token patterns."""
    cleaned = [re.escape(tok.strip()) for tok in tokens if tok and tok.strip()]
    if not cleaned:
        return None
    return re.compile("(?:" + "|".join(cleaned) + ")", re.IGNORECASE)
