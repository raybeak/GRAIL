"""Stdlib-only schema-contract validator for GRAIL JSON datasets (OOB-02).

Machine-readable schemas live under ``config/schemas/`` and use JSON Schema
Draft 2020-12. This module enforces the same hard contracts without any
third-party dependency and emits deterministic, actionable diagnostics.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
import re
from typing import Any, Iterable

SCHEMA_KINDS = ("r1", "r2", "r3_pricing", "domainRules")

_SCHEMA_FILES: dict[str, str] = {
    "r1": "config/schemas/r1.schema.json",
    "r2": "config/schemas/r2.schema.json",
    "r3_pricing": "config/schemas/r3_pricing.schema.json",
    "domainRules": "config/schemas/domainRules.schema.json",
}

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _requireKind(kind: str) -> None:
    if kind not in SCHEMA_KINDS:
        supported = ", ".join(SCHEMA_KINDS)
        raise ValueError(f"Unsupported schema kind: {kind!r}. Supported kinds: {supported}.")


def _schemaHint(kind: str) -> str:
    return _SCHEMA_FILES[kind]


def _isNonEmptyString(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _isIntNonBool(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parseIsoDate(value: object) -> _dt.date | None:
    if not isinstance(value, str) or _ISO_DATE_RE.fullmatch(value) is None:
        return None
    try:
        return _dt.date.fromisoformat(value)
    except ValueError:
        return None


class _Collector:
    """Collects paired error and remediation entries deterministically."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.errors: list[str] = []
        self.remediation: list[str] = []

    def fail(self, location: str, message: str, fix: str) -> None:
        self.errors.append(f"{location}: {message}")
        self.remediation.append(f"{location}: {fix}")

    def requireNonEmptyString(self, record: dict[str, Any], field: str, location: str) -> None:
        if field not in record:
            self.fail(
                location,
                f"missing required field '{field}'",
                f"add '{field}' as a non-empty string (see {_schemaHint(self.kind)})",
            )
        elif not isinstance(record[field], str):
            self.fail(
                location,
                f"field '{field}' must be a string, got {type(record[field]).__name__}",
                f"set '{field}' to a non-empty string (see {_schemaHint(self.kind)})",
            )
        elif record[field].strip() == "":
            self.fail(
                location,
                f"field '{field}' must be a non-empty string",
                f"provide a non-blank value for '{field}' (see {_schemaHint(self.kind)})",
            )

    def optionalString(self, record: dict[str, Any], field: str, location: str) -> None:
        if field in record and not isinstance(record[field], str):
            self.fail(
                location,
                f"optional field '{field}' must be a string, got {type(record[field]).__name__}",
                f"convert '{field}' to a string or remove the key (see {_schemaHint(self.kind)})",
            )

    def optionalObject(self, record: dict[str, Any], field: str, location: str) -> None:
        if field in record and not isinstance(record[field], dict):
            self.fail(
                location,
                f"optional field '{field}' must be an object, got {type(record[field]).__name__}",
                f"convert '{field}' to a JSON object or remove the key (see {_schemaHint(self.kind)})",
            )

    def result(self, sourceLabel: str, itemCount: int) -> dict[str, Any]:
        return {
            "ok": len(self.errors) == 0,
            "file": sourceLabel,
            "kind": self.kind,
            "itemCount": itemCount,
            "errors": self.errors,
            "remediation": self.remediation,
        }


def _validateR1(data: object, col: _Collector) -> int:
    if not isinstance(data, list):
        col.fail(
            "$",
            f"root must be a JSON array of R1 objects, got {type(data).__name__}",
            f"wrap records in a top-level JSON array (see {_schemaHint('r1')})",
        )
        return 0
    if len(data) < 1:
        col.fail(
            "$",
            "root array must contain at least one R1 object (minItems: 1)",
            f"add at least one R1 record to the array (see {_schemaHint('r1')})",
        )
        return 0
    seenIds: dict[str, int] = {}
    for index, record in enumerate(data):
        loc = f"$[{index}]"
        if not isinstance(record, dict):
            col.fail(
                loc,
                f"record must be an object, got {type(record).__name__}",
                f"replace array element with an R1 object (see {_schemaHint('r1')})",
            )
            continue
        if len(record) == 0:
            col.fail(
                loc,
                "record object must not be empty (minProperties: 1)",
                f"populate the object with required R1 fields (see {_schemaHint('r1')})",
            )
            continue
        for field in ("r1_id", "product_line", "title", "specs_text"):
            col.requireNonEmptyString(record, field, loc)
        col.optionalString(record, "ksic_code", loc)
        col.optionalString(record, "admin_bridge_tags", loc)
        col.optionalObject(record, "metadata_json", loc)
        r1Id = record.get("r1_id")
        if isinstance(r1Id, str) and r1Id.strip() != "":
            if r1Id in seenIds:
                col.fail(
                    loc,
                    f"duplicate r1_id '{r1Id}' (first seen at $[{seenIds[r1Id]}])",
                    f"assign a unique r1_id to this record; '{r1Id}' is already used (see {_schemaHint('r1')})",
                )
            else:
                seenIds[r1Id] = index
    return len(data)


def _validateR2(data: object, col: _Collector) -> int:
    if not isinstance(data, list):
        col.fail(
            "$",
            f"root must be a JSON array of R2 objects, got {type(data).__name__}",
            f"wrap notices in a top-level JSON array (see {_schemaHint('r2')})",
        )
        return 0
    if len(data) < 1:
        col.fail(
            "$",
            "root array must contain at least one R2 object (minItems: 1)",
            f"add at least one R2 grant notice to the array (see {_schemaHint('r2')})",
        )
        return 0
    seenIds: dict[str, int] = {}
    for index, record in enumerate(data):
        loc = f"$[{index}]"
        if not isinstance(record, dict):
            col.fail(
                loc,
                f"record must be an object, got {type(record).__name__}",
                f"replace array element with an R2 object (see {_schemaHint('r2')})",
            )
            continue
        if len(record) == 0:
            col.fail(
                loc,
                "record object must not be empty (minProperties: 1)",
                f"populate the object with required R2 fields (see {_schemaHint('r2')})",
            )
            continue
        for field in (
            "r2_id",
            "title",
            "agency",
            "region",
            "support_text",
            "target_text",
        ):
            col.requireNonEmptyString(record, field, loc)
        validFrom = _parseIsoDate(record.get("valid_from"))
        deadline = _parseIsoDate(record.get("deadline"))
        if "valid_from" not in record:
            col.fail(
                loc,
                "missing required field 'valid_from'",
                f"add 'valid_from' in YYYY-MM-DD format (see {_schemaHint('r2')})",
            )
        elif validFrom is None:
            col.fail(
                loc,
                "field 'valid_from' must be a valid ISO date in YYYY-MM-DD format",
                f"set 'valid_from' to a real calendar date such as 2026-12-01 (see {_schemaHint('r2')})",
            )
        if "deadline" not in record:
            col.fail(
                loc,
                "missing required field 'deadline'",
                f"add 'deadline' in YYYY-MM-DD format (see {_schemaHint('r2')})",
            )
        elif deadline is None:
            col.fail(
                loc,
                "field 'deadline' must be a valid ISO date in YYYY-MM-DD format",
                f"set 'deadline' to a real calendar date such as 2027-01-15 (see {_schemaHint('r2')})",
            )
        if validFrom is not None and deadline is not None and validFrom > deadline:
            col.fail(
                loc,
                f"valid_from ({validFrom.isoformat()}) must be less than or equal to deadline ({deadline.isoformat()})",
                f"swap or correct 'valid_from'/'deadline' so valid_from <= deadline (see {_schemaHint('r2')})",
            )
        col.optionalString(record, "hashtags", loc)
        col.optionalString(record, "detail_url", loc)
        col.optionalString(record, "source_api", loc)
        col.optionalObject(record, "metadata_json", loc)
        r2Id = record.get("r2_id")
        if isinstance(r2Id, str) and r2Id.strip() != "":
            if r2Id in seenIds:
                col.fail(
                    loc,
                    f"duplicate r2_id '{r2Id}' (first seen at $[{seenIds[r2Id]}])",
                    f"assign a unique r2_id to this notice; '{r2Id}' is already used (see {_schemaHint('r2')})",
                )
            else:
                seenIds[r2Id] = index
    return len(data)


def _validateStringArray(
    record: dict[str, Any],
    field: str,
    loc: str,
    col: _Collector,
    *,
    nonEmptyStrings: bool,
    required: bool,
    minItems: int = 0,
) -> None:
    if field not in record:
        if required:
            col.fail(
                loc,
                f"missing required field '{field}'",
                f"add '{field}' as a JSON array of strings (see {_schemaHint(col.kind)})",
            )
        return
    value = record[field]
    if not isinstance(value, list):
        col.fail(
            loc,
            f"field '{field}' must be an array, got {type(value).__name__}",
            f"set '{field}' to a JSON array of strings (see {_schemaHint(col.kind)})",
        )
        return
    if len(value) < minItems:
        col.fail(
            loc,
            f"field '{field}' must contain at least {minItems} item(s)",
            f"add entries to '{field}' (see {_schemaHint(col.kind)})",
        )
    for subIndex, entry in enumerate(value):
        if not isinstance(entry, str):
            col.fail(
                f"{loc}.{field}[{subIndex}]",
                f"array entry must be a string, got {type(entry).__name__}",
                f"replace this entry with a string (see {_schemaHint(col.kind)})",
            )
        elif nonEmptyStrings and entry.strip() == "":
            col.fail(
                f"{loc}.{field}[{subIndex}]",
                "array entry must be a non-empty string",
                f"remove or populate the blank entry in '{field}' (see {_schemaHint(col.kind)})",
            )


def _validateR3Pricing(
    data: object,
    col: _Collector,
    knownR1Ids: set[str] | None,
) -> int:
    if not isinstance(data, dict):
        col.fail(
            "$",
            f"root must be a JSON object, got {type(data).__name__}",
            f"wrap dataset metadata and items in a single top-level object (see {_schemaHint('r3_pricing')})",
        )
        return 0
    for field in ("dataset_id", "effective_tag", "currency"):
        col.requireNonEmptyString(data, field, "$")
    items = data.get("items")
    if "items" not in data:
        col.fail(
            "$",
            "missing required field 'items'",
            f"add 'items' as a non-empty JSON array of pricing objects (see {_schemaHint('r3_pricing')})",
        )
        return 0
    if not isinstance(items, list):
        col.fail(
            "$.items",
            f"field 'items' must be an array, got {type(items).__name__}",
            f"set 'items' to a non-empty JSON array (see {_schemaHint('r3_pricing')})",
        )
        return 0
    if len(items) < 1:
        col.fail(
            "$.items",
            "field 'items' must contain at least one pricing object (minItems: 1)",
            f"add at least one pricing item with r3_id, category, price_amount or price_krw, and linked_r1_id (see {_schemaHint('r3_pricing')})",
        )
        return 0
    seenIds: dict[str, int] = {}
    for index, item in enumerate(items):
        loc = f"$.items[{index}]"
        if not isinstance(item, dict):
            col.fail(
                loc,
                f"pricing item must be an object, got {type(item).__name__}",
                f"replace array element with a pricing object (see {_schemaHint('r3_pricing')})",
            )
            continue
        if len(item) == 0:
            col.fail(
                loc,
                "pricing item object must not be empty (minProperties: 1)",
                f"populate the item with required pricing fields (see {_schemaHint('r3_pricing')})",
            )
            continue
        for field in ("r3_id", "category", "linked_r1_id"):
            col.requireNonEmptyString(item, field, loc)
        hasPriceAmount = "price_amount" in item
        hasPriceKrw = "price_krw" in item
        if not hasPriceAmount and not hasPriceKrw:
            col.fail(
                loc,
                "must define either 'price_amount' or 'price_krw'",
                f"add 'price_amount' and/or 'price_krw' as an integer >= 0 (see {_schemaHint('r3_pricing')})",
            )
        for field in ("price_amount", "price_krw"):
            if field not in item:
                continue
            value = item[field]
            if not _isIntNonBool(value):
                col.fail(
                    loc,
                    f"field '{field}' must be an integer (not boolean), got {type(value).__name__}",
                    f"set '{field}' to an integer >= 0 (see {_schemaHint('r3_pricing')})",
                )
            elif value < 0:
                col.fail(
                    loc,
                    f"field '{field}' must be >= 0, got {value}",
                    f"set '{field}' to a non-negative integer (see {_schemaHint('r3_pricing')})",
                )
        linkedR1Id = item.get("linked_r1_id")
        if (
            knownR1Ids is not None
            and isinstance(linkedR1Id, str)
            and linkedR1Id.strip() != ""
            and linkedR1Id not in knownR1Ids
        ):
            col.fail(
                loc,
                f"linked_r1_id '{linkedR1Id}' does not reference a known r1_id",
                f"set 'linked_r1_id' to an existing r1_id from the R1 dataset or add the missing R1 record (see {_schemaHint('r3_pricing')})",
            )
        r3Id = item.get("r3_id")
        if isinstance(r3Id, str) and r3Id.strip() != "":
            if r3Id in seenIds:
                col.fail(
                    loc,
                    f"duplicate r3_id '{r3Id}' (first seen at $.items[{seenIds[r3Id]}])",
                    f"assign a unique r3_id to this item; '{r3Id}' is already used (see {_schemaHint('r3_pricing')})",
                )
            else:
                seenIds[r3Id] = index
    return len(items)


def _validateDomainRules(data: object, col: _Collector) -> int:
    if not isinstance(data, dict):
        col.fail(
            "$",
            f"root must be a JSON object, got {type(data).__name__}",
            f"wrap domain rule fields in a single top-level JSON object (see {_schemaHint('domainRules')})",
        )
        return 0
    col.requireNonEmptyString(data, "organizationName", "$")
    col.requireNonEmptyString(data, "contactPhone", "$")
    _validateStringArray(
        data,
        "targetRegions",
        "$",
        col,
        nonEmptyStrings=True,
        required=True,
        minItems=1,
    )
    _validateStringArray(
        data,
        "grantIntentHints",
        "$",
        col,
        nonEmptyStrings=False,
        required=True,
    )
    if "productLineHints" not in data:
        col.fail(
            "$",
            "missing required field 'productLineHints'",
            f"add 'productLineHints' as an object mapping line names to string arrays (see {_schemaHint('domainRules')})",
        )
    elif not isinstance(data["productLineHints"], dict):
        col.fail(
            "$",
            f"field 'productLineHints' must be an object, got {type(data['productLineHints']).__name__}",
            f"set 'productLineHints' to an object of string arrays (see {_schemaHint('domainRules')})",
        )
    else:
        for lineKey, hints in data["productLineHints"].items():
            keyLoc = f"$.productLineHints.{lineKey}"
            if not isinstance(hints, list):
                col.fail(
                    keyLoc,
                    f"product line hints must be an array, got {type(hints).__name__}",
                    f"set '{keyLoc}' to an array of strings (see {_schemaHint('domainRules')})",
                )
                continue
            for hintIndex, hint in enumerate(hints):
                if not isinstance(hint, str):
                    col.fail(
                        f"{keyLoc}[{hintIndex}]",
                        f"hint must be a string, got {type(hint).__name__}",
                        f"replace with a string hint (see {_schemaHint('domainRules')})",
                    )

    col.optionalString(data, "organizationLocation", "$")
    col.optionalString(data, "mandatoryNotice", "$")
    for field in (
        "defaultAllowedUrlHosts",
        "nonTargetRegions",
        "regionTokens",
    ):
        _validateStringArray(
            data,
            field,
            "$",
            col,
            nonEmptyStrings=True,
            required=False,
        )
    for field in (
        "genericR1TitleTokens",
        "domainProtectAllowlist",
        "hardGateBanKeywords",
        "startupTrackPatterns",
        "matureAgePatterns",
        "nonStartupAlternativeHints",
        "electricMandatoryTokens",
        "explicitElectricExemptTokens",
    ):
        _validateStringArray(
            data,
            field,
            "$",
            col,
            nonEmptyStrings=False,
            required=False,
        )
    for field in ("stageAForbiddenPatterns", "stageBForbiddenPatterns", "stageCForbiddenPatterns"):
        if field not in data:
            continue
        value = data[field]
        if not isinstance(value, list):
            col.fail(
                "$",
                f"field '{field}' must be an array of [category, pattern] pairs, got {type(value).__name__}",
                f"set '{field}' to an array of 2-element string arrays (see {_schemaHint('domainRules')})",
            )
            continue
        for pairIndex, pair in enumerate(value):
            pairLoc = f"$.{field}[{pairIndex}]"
            if not isinstance(pair, list) or len(pair) != 2:
                col.fail(
                    pairLoc,
                    "forbidden pattern entry must be a 2-element array [category, pattern]",
                    f"format '{pairLoc}' as [\"CATEGORY\", \"pattern\"] (see {_schemaHint('domainRules')})",
                )
                continue
            for partIndex, part in enumerate(pair):
                if not isinstance(part, str):
                    col.fail(
                        f"{pairLoc}[{partIndex}]",
                        f"forbidden pattern element must be a string, got {type(part).__name__}",
                        f"convert both elements of '{pairLoc}' to strings (see {_schemaHint('domainRules')})",
                    )
    return 1


def validateJsonData(
    data: object,
    kind: str,
    sourceLabel: str = "<memory>",
    *,
    knownR1Ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Validate parsed JSON data against a GRAIL schema contract.

    Never raises for schema violations; raises ``ValueError`` only when
    ``kind`` is not one of ``SCHEMA_KINDS``. When ``knownR1Ids`` is supplied,
    ``r3_pricing`` items are also cross-checked against that set of R1 IDs.
    """
    _requireKind(kind)
    col = _Collector(kind)
    r1IdSet: set[str] | None = None
    if knownR1Ids is not None:
        r1IdSet = {str(value) for value in knownR1Ids}
    if kind == "r1":
        itemCount = _validateR1(data, col)
    elif kind == "r2":
        itemCount = _validateR2(data, col)
    elif kind == "r3_pricing":
        itemCount = _validateR3Pricing(data, col, r1IdSet)
    else:
        itemCount = _validateDomainRules(data, col)
    return col.result(sourceLabel, itemCount)


def validateJsonFile(filePath: Path | str, kind: str) -> dict[str, Any]:
    """Load a JSON file from disk and validate it against a schema contract."""
    _requireKind(kind)
    label = str(filePath)
    schemaHint = _schemaHint(kind)
    path = Path(filePath)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {
            "ok": False,
            "file": label,
            "kind": kind,
            "itemCount": 0,
            "errors": [f"file not found: {label}"],
            "remediation": [
                f"create or correct the path '{label}' so it points to an existing JSON file matching {schemaHint}"
            ],
        }
    except (OSError, UnicodeDecodeError) as exc:
        return {
            "ok": False,
            "file": label,
            "kind": kind,
            "itemCount": 0,
            "errors": [f"unable to read file '{label}' as UTF-8 ({type(exc).__name__})"],
            "remediation": [
                f"ensure '{label}' is a readable UTF-8 JSON file matching {schemaHint} and try again"
            ],
        }
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "file": label,
            "kind": kind,
            "itemCount": 0,
            "errors": [
                f"invalid JSON in '{label}' at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ],
            "remediation": [
                f"fix the JSON syntax error at line {exc.lineno}, column {exc.colno} in '{label}' and re-validate against {schemaHint}"
            ],
        }
    return validateJsonData(data, kind, sourceLabel=label)
