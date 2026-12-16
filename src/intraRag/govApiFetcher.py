"""Bizinfo/data.go.kr grant fetcher, unified normalizer, per-field DF cutoff, and R'_2 ingestion (WBS 3.1)."""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import html
import json
import math
import re
import sqlite3
from typing import Any
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

from intraRag.catalogBridgeStore import (
    buildAndSwapR2Snapshot,
    computeCanonicalHash,
    initDatabase,
    openConnection,
)
from intraRag.config import loadConfig
from intraRag.domainRules import loadDomainRules
from intraRag.hardFilterEngine import (
    evaluateGrantHardGate,
    sanitizeRecordStageB,
)

_RULES = loadDomainRules()

KST_TZ = ZoneInfo("Asia/Seoul")
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
DATE_TOKEN_RE = re.compile(r"(?<!\d)(?:(\d{4})[.\-/](\d{2})[.\-/](\d{2})|(\d{4})(\d{2})(\d{2}))(?!\d)")
TOKEN_SPLIT_RE = re.compile(r"[0-9]+(?:[,.][0-9]+)*|[0-9A-Za-z가-힣]+")
PURE_NUMERIC_RE = re.compile(r"^[0-9]+(?:[,.][0-9]+)*$")

DOMAIN_PROTECT_ALLOWLIST: frozenset[str] = _RULES.domainProtectAllowlist

EXPLICIT_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "제출서류 일체",
    "제출서류일체",
    "접수처 및 문의처",
    "별첨 참조",
    "별첨 확인",
    "접수처",
    "문의처",
    "별첨",
)
EXPLICIT_BOILERPLATE_RE = re.compile(
    r"(?<![0-9A-Za-z가-힣])(?:"
    + "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in EXPLICIT_BOILERPLATE_PHRASES)
    + r")(?![0-9A-Za-z가-힣])"
)


def kstToday(nowKst: datetime.datetime | None = None) -> datetime.date:
    """Return the current calendar date in Asia/Seoul."""
    if nowKst is not None:
        return nowKst.astimezone(KST_TZ).date() if nowKst.tzinfo else nowKst.date()
    return datetime.datetime.now(KST_TZ).date()


def redactUrl(url: str) -> str:
    """Strip query parameters and userinfo from a URL so API keys are never logged."""
    parts = urllib.parse.urlsplit(url)
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    redacted = urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    return f"{redacted}?[REDACTED]" if parts.query else redacted


def stripHtml(raw: str) -> str:
    """Decode HTML entities, strip markup tags, and collapse whitespace."""
    unescaped = html.unescape(raw or "")
    noTags = HTML_TAG_RE.sub(" ", unescaped)
    return WHITESPACE_RE.sub(" ", noTags).strip()


def parseKoreanDateRange(raw: str) -> tuple[str | None, str | None]:
    """Parse date ranges like '2026-03-03 ~ 2026-12-31' or '20261201~20270120' into ISO dates."""
    if not raw:
        return (None, None)
    matches = DATE_TOKEN_RE.findall(raw)
    if len(matches) < 2:
        return (None, None)

    def _toDate(groups: tuple[str, ...]) -> datetime.date:
        if groups[0]:
            return datetime.date(int(groups[0]), int(groups[1]), int(groups[2]))
        return datetime.date(int(groups[3]), int(groups[4]), int(groups[5]))

    try:
        start = _toDate(matches[0])
        end = _toDate(matches[1])
    except ValueError:
        return (None, None)

    if start > end:
        return (None, None)
    return (start.isoformat(), end.isoformat())


def deriveRegionFromBizinfo(jrsdInsttNm: str, title: str, hashtags: str) -> str:
    """Derive normalized region when API lacks a dedicated region field."""
    combined = f"{jrsdInsttNm} {title} {hashtags}"
    combinedLower = combined.lower()
    for target in _RULES.targetRegions:
        tNorm = target.strip()
        if tNorm and tNorm.lower() not in {"national", "전국"} and tNorm.lower() in combinedLower:
            return tNorm

    for label in _RULES.nonTargetRegions:
        if label in jrsdInsttNm or f"[{label}" in title:
            return label

    if any(tok in jrsdInsttNm for tok in ("부", "청", "공사", "공단", "진흥원", "중앙", "Ministry", "Agency")):
        return "National"
    return "unclear"


def normalizeBizinfoItem(raw: dict[str, Any], sourceApi: str = "bizinfo") -> dict[str, Any]:
    """Normalize either a live Bizinfo/data.go.kr item or an offline seed item into R'_2 schema."""
    if "r2_id" in raw and "support_text" in raw:
        metaObj = dict(raw.get("metadata_json") or {})
        title = str(raw["title"]).strip()
        agency = str(raw["agency"]).strip()
        region = str(raw["region"]).strip()
        supportText = stripHtml(str(raw["support_text"]))
        targetText = stripHtml(str(raw["target_text"]))
        hashtags = str(raw.get("hashtags") or "").strip()
        validFrom = str(raw.get("valid_from") or "").strip()
        deadline = str(raw.get("deadline") or "").strip()
        detailUrl = str(raw.get("detail_url") or "").strip()
        excAgency = str(raw.get("exc_agency") or "").strip()
        catLarge = str(raw.get("category_large") or "").strip()
        catMid = str(raw.get("category_mid") or "").strip()
        r2Id = str(raw["r2_id"]).strip()
        resolvedSource = str(raw.get("source_api") or sourceApi)
    else:
        r2Id = str(raw.get("pblancId") or "").strip()
        title = stripHtml(str(raw.get("pblancNm") or ""))
        agency = stripHtml(str(raw.get("jrsdInsttNm") or ""))
        excAgency = stripHtml(str(raw.get("excInsttNm") or ""))
        catLarge = stripHtml(str(raw.get("pldirSportRealmLclasCodeNm") or ""))
        catMid = stripHtml(str(raw.get("pldirSportRealmMlsfcCodeNm") or ""))
        hashtags = stripHtml(str(raw.get("hashtags") or ""))
        supportText = stripHtml(str(raw.get("bsnsSumryCn") or ""))
        trgetNm = stripHtml(str(raw.get("trgetNm") or ""))
        targetText = f"{trgetNm} {hashtags}".strip() if hashtags else trgetNm
        rawPeriod = str(raw.get("reqstBeginEndDe") or "").strip()
        parsedFrom, parsedEnd = parseKoreanDateRange(rawPeriod)
        validFrom = parsedFrom or ""
        deadline = parsedEnd or ""
        detailUrl = str(raw.get("pblancUrl") or "").strip()
        region = deriveRegionFromBizinfo(agency, title, hashtags)
        resolvedSource = sourceApi
        metaObj = {
            "rawPeriod": rawPeriod,
            "fileNm": str(raw.get("fileNm") or ""),
            "printFileNm": str(raw.get("printFileNm") or ""),
            "refrncNm": str(raw.get("refrncNm") or ""),
            "rceptEngnHmpgUrl": str(raw.get("rceptEngnHmpgUrl") or ""),
            "creatPnttm": str(raw.get("creatPnttm") or ""),
            "updtPnttm": str(raw.get("updtPnttm") or ""),
            "inqireCo": str(raw.get("inqireCo") or ""),
        }

    # Exclude rotating JWT downloadToken URLs (flpthNm/printFlpthNm) and hit counters from content_hash.
    semanticHashPayload = {
        "r2_id": r2Id,
        "title": title,
        "agency": agency,
        "region": region,
        "support_text": supportText,
        "target_text": targetText,
        "hashtags": hashtags,
        "valid_from": validFrom,
        "deadline": deadline,
    }
    contentHash = computeCanonicalHash(semanticHashPayload)

    return {
        "r2_id": r2Id,
        "source_api": resolvedSource,
        "title": title,
        "agency": agency,
        "exc_agency": excAgency,
        "category_large": catLarge,
        "category_mid": catMid,
        "hashtags": hashtags,
        "region": region,
        "support_text": supportText,
        "target_text": targetText,
        "valid_from": validFrom,
        "deadline": deadline,
        "detail_url": detailUrl,
        "metadata_json": metaObj,
        "content_hash": contentHash,
    }


def _tokenizeField(text: str) -> set[str]:
    tokens: set[str] = set()
    for rawTok in TOKEN_SPLIT_RE.findall(text or ""):
        tok = rawTok.lower()
        if len(tok) < 2 or PURE_NUMERIC_RE.match(tok) or tok in DOMAIN_PROTECT_ALLOWLIST:
            continue
        tokens.add(tok)
    return tokens


def computePerFieldDfStopwords(
    records: list[dict[str, Any]],
    fields: tuple[str, ...] = ("support_text", "target_text"),
    threshold: float = 0.75,
    minCorpusSize: int = 10,
    minAbsDf: int = 5,
) -> dict[str, set[str]]:
    """Compute high-DF stop-tokens separately per field over all Hard-Gate-passing records."""
    totalDocs = len(records)
    result: dict[str, set[str]] = {field: set() for field in fields}
    if totalDocs < minCorpusSize:
        return result

    for field in fields:
        counts: Counter[str] = Counter()
        for rec in records:
            counts.update(_tokenizeField(str(rec.get(field) or "")))
        result[field] = {
            tok
            for tok, df in counts.items()
            if df >= minAbsDf and (df / totalDocs) > threshold
        }

    return result


def stripBoilerplateAndDfTerms(text: str, dfStopwords: set[str]) -> str:
    """Remove explicit bureaucratic phrases and high-DF tokens while preserving numerics, domain nouns, and punctuation."""
    cleaned = EXPLICIT_BOILERPLATE_RE.sub(" ", text or "")

    if dfStopwords:
        def _keepOrDrop(match: re.Match[str]) -> str:
            tok = match.group(0)
            low = tok.lower()
            if PURE_NUMERIC_RE.match(low) or low in DOMAIN_PROTECT_ALLOWLIST:
                return tok
            return "" if low in dfStopwords else tok

        cleaned = TOKEN_SPLIT_RE.sub(_keepOrDrop, cleaned)

    # Remove orphan hyphen/slash connectors exposed when an adjacent token was stripped.
    cleaned = re.sub(r"(?<=[0-9A-Za-z가-힣])[-/]+(?=\s|$|[,.)\]])", "", cleaned)
    cleaned = re.sub(r"(?:(?<=^)|(?<=\s))[-/]+(?=[0-9A-Za-z가-힣])", "", cleaned)
    # Tidy spaces left before punctuation after token removal without dropping punctuation.
    cleaned = re.sub(r"\s+([,.)\]])", r"\1", cleaned)
    cleaned = re.sub(r"([(\[])\s+", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\)|\[\s*\]", "", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def ingestR2Snapshot(
    conn: sqlite3.Connection,
    rawRecords: list[dict[str, Any]],
    todayKst: datetime.date,
    snapshotVersion: str,
    sourceApi: str = "bizinfo",
    embeddingModel: str = "sionic-ai/comsat-embed-ko-8b-preview",
    embeddingDim: int = 4096,
    r1ContentHash: str = "R1_ON_HOLD",
    dfThreshold: float = 0.75,
    npzSha256: str = "",
) -> dict[str, Any]:
    """Deduplicate, sanitize Stage-B, Hard-Gate filter, DF-clean, and Build-Then-Swap atomically."""
    dedupedById: dict[str, dict[str, Any]] = {}
    duplicateIdsSkipped = 0
    for item in rawRecords:
        norm = normalizeBizinfoItem(item, sourceApi=sourceApi)
        r2Id = norm["r2_id"]
        if not r2Id:
            continue
        if r2Id in dedupedById:
            duplicateIdsSkipped += 1
        dedupedById[r2Id] = norm
    normalizedRecords = list(dedupedById.values())

    passingRecords: list[dict[str, Any]] = []
    failingRecords: list[dict[str, Any]] = []
    rejectionReasons: Counter[str] = Counter()

    for rec in normalizedRecords:
        rec, stageBBans, quarantineStageB = sanitizeRecordStageB(rec)
        gate = evaluateGrantHardGate(rec, todayKst=todayKst)

        passed = gate.passed and not quarantineStageB
        reason = "STAGE_B_QUARANTINE" if quarantineStageB and gate.passed else gate.reason

        meta = dict(rec.get("metadata_json") or {})
        meta["region_unclear"] = gate.regionUnclear
        meta["hard_gate_reason"] = reason
        if stageBBans:
            meta["stage_b_stripped"] = stageBBans
        rec["metadata_json"] = meta
        rec["negative_flags"] = list(gate.negativeFlags)
        rec["hard_gate_passed"] = 1 if passed else 0

        if passed:
            passingRecords.append(rec)
        else:
            rejectionReasons[reason] += 1
            failingRecords.append(rec)

    dfStopwords = computePerFieldDfStopwords(passingRecords, threshold=dfThreshold)
    for rec in passingRecords:
        rec["support_text"] = stripBoilerplateAndDfTerms(rec["support_text"], dfStopwords["support_text"])
        rec["target_text"] = stripBoilerplateAndDfTerms(rec["target_text"], dfStopwords["target_text"])

    allForDb = passingRecords + failingRecords
    dbStats = buildAndSwapR2Snapshot(
        conn=conn,
        snapshotVersion=snapshotVersion,
        embeddingModel=embeddingModel,
        embeddingDim=embeddingDim,
        r1ContentHash=r1ContentHash,
        grants=allForDb,
        npzSha256=npzSha256,
    )

    return {
        "snapshotVersion": snapshotVersion,
        "totalInput": len(rawRecords),
        "uniqueRecords": len(normalizedRecords),
        "duplicateIdsSkipped": duplicateIdsSkipped,
        "passedCount": len(passingRecords),
        "failedCount": len(failingRecords),
        "rejectionReasons": dict(rejectionReasons),
        "dfStopwordsCounts": {k: len(v) for k, v in dfStopwords.items()},
        **dbStats,
    }


def _httpGetJson(url: str, timeout: int = 15) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "intraRag/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)
    except Exception as exc:
        safeUrl = redactUrl(url)
        # Do NOT chain `from exc` so raw urllib error messages with query secrets never leak in tracebacks.
        raise RuntimeError(f"HTTP fetch failed for {safeUrl}: {type(exc).__name__}") from None


def _extractDataGoKrItems(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    respObj = payload.get("response") or {}
    header = respObj.get("header") or {}
    code = str(header.get("resultCode") or "")
    if code and code != "00":
        raise RuntimeError(f"data.go.kr error resultCode={code!r} msg={header.get('resultMsg')!r}")

    body = respObj.get("body") or {}
    totalCount = int(body.get("totalCount") or 0)
    rawItems = body.get("items")
    if isinstance(rawItems, dict):
        inner = rawItems.get("item")
    else:
        inner = rawItems

    if not inner:
        return ([], totalCount)
    if isinstance(inner, dict):
        return ([inner], totalCount)
    if isinstance(inner, list):
        return (inner, totalCount)
    return ([], totalCount)


def fetchDataGoKrBizinfoLive(
    serviceKey: str,
    pageSize: int = 100,
    maxResults: int | None = None,
    updtPnttm: str | None = None,
    httpGetFn: Any = _httpGetJson,
) -> list[dict[str, Any]]:
    """Fetch paginated live Bizinfo items from Primary data.go.kr 1421000/bizinfo/pblancBsnsService."""
    if not serviceKey:
        raise ValueError("DATA_GO_KR_SERVICE_KEY is required for live fetch")
    if pageSize <= 0:
        raise ValueError("pageSize must be positive")

    rawKey = urllib.parse.unquote(serviceKey)
    collected: list[dict[str, Any]] = []
    pageNo = 1
    totalPages: int | None = None

    while True:
        rowsWanted = pageSize if maxResults is None else min(pageSize, maxResults - len(collected))
        if rowsWanted <= 0:
            break
        params: dict[str, str] = {
            "serviceKey": rawKey,
            "dataType": "json",
            "pageNo": str(pageNo),
            "numOfRows": str(rowsWanted),
        }
        if updtPnttm:
            params["updtPnttm"] = updtPnttm
        url = f"https://apis.data.go.kr/1421000/bizinfo/pblancBsnsService?{urllib.parse.urlencode(params)}"
        payload = httpGetFn(url)
        items, totalCount = _extractDataGoKrItems(payload)
        if not items:
            break
        collected.extend(items)

        if totalPages is None and totalCount > 0:
            totalPages = math.ceil(totalCount / pageSize)
        if maxResults is not None and len(collected) >= maxResults:
            break
        if totalPages is not None and pageNo >= totalPages:
            break
        if len(items) < rowsWanted:
            break
        pageNo += 1

    return collected[:maxResults] if maxResults is not None else collected


def fetchBizinfoDirectLive(
    apiKey: str,
    searchCnt: int = 100,
    httpGetFn: Any = _httpGetJson,
) -> list[dict[str, Any]]:
    """Fetch live Bizinfo items from Fallback bizinfo.go.kr/uss/rss/bizinfoApi.do."""
    if not apiKey:
        raise ValueError("BIZINFO_API_KEY is required for live fallback fetch")
    params = urllib.parse.urlencode(
        {
            "crtfcKey": apiKey,
            "dataType": "json",
            "searchCnt": str(searchCnt),
        }
    )
    url = f"https://www.bizinfo.go.kr/uss/rss/bizinfoApi.do?{params}"
    payload = httpGetFn(url)
    if "reqErr" in payload:
        raise RuntimeError(f"Bizinfo direct API error: {payload['reqErr']}")
    items = payload.get("jsonArray") or []
    return list(items) if isinstance(items, list) else []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest R'_2 snapshot into intraRag SQLite DB.")
    parser.add_argument("--live", action="store_true", help="Fetch live records from data.go.kr/Bizinfo.")
    parser.add_argument("--limit", type=int, default=100, help="Max records to fetch in --live mode (0 = all).")
    parser.add_argument("--snapshot-version", default="", help="Override snapshot_version ID.")
    args = parser.parse_args(argv)

    cfg = loadConfig()
    if args.live:
        maxRes = None if args.limit <= 0 else args.limit
        try:
            rawRecords = fetchDataGoKrBizinfoLive(cfg.dataGoKrServiceKey, maxResults=maxRes)
            sourceApi = "data_go_kr_pblancBsnsService"
        except Exception as primaryErr:
            if not cfg.bizinfoApiKey:
                raise primaryErr
            rawRecords = fetchBizinfoDirectLive(cfg.bizinfoApiKey, searchCnt=args.limit or 1500)
            sourceApi = "bizinfo_direct"
    else:
        seedPath = cfg.dataRawDir / "r2RawSnapshot.json"
        rawRecords = json.loads(seedPath.read_text(encoding="utf-8"))
        sourceApi = "offline_seed"

    snapVer = args.snapshot_version or datetime.datetime.now(datetime.timezone.utc).strftime("snap_%Y%m%dT%H%M%SZ")
    conn = openConnection(cfg.sqliteDbPath)
    try:
        initDatabase(conn)
        summary = ingestR2Snapshot(
            conn=conn,
            rawRecords=rawRecords,
            todayKst=kstToday(),
            snapshotVersion=snapVer,
            sourceApi=sourceApi,
            embeddingModel=cfg.embeddingModel,
        )
    finally:
        conn.close()

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
