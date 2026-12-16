"""Runtime configuration and path resolution for intraRag."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

DEFAULT_EMBEDDING_MODEL = "sionic-ai/comsat-embed-ko-8b-preview"
DEFAULT_CHAT_MODEL = "raon-1-mini"


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration resolved from environment variables."""

    repoRoot: Path
    dataRawDir: Path
    dataProcessedDir: Path
    dataCacheDir: Path
    dataArtifactsDir: Path
    sqliteDbPath: Path
    aiEmbeddingApiKey: str
    aiEmbeddingUrl: str
    aiChatApiKey: str
    aiChatUrl: str
    embeddingModel: str
    chatModel: str
    bizinfoApiKey: str
    dataGoKrServiceKey: str
    evalMode: bool
    embeddingDim: int | None = None
    reasoningEffort: str | None = None


def _parseBool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean environment value: {raw!r}")


def _parseOptionalPositiveInt(raw: str | None) -> int | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid positive integer environment value: {raw!r}") from exc
    if value < 1:
        raise ValueError(f"Invalid positive integer environment value: {raw!r}")
    return value


def _parseOptionalReasoningEffort(raw: str | None) -> str | None:
    if raw is None or raw.strip() == "":
        return None
    normalized = raw.strip().lower()
    if normalized not in {"low", "medium", "high"}:
        raise ValueError(f"Invalid reasoning effort environment value: {raw!r}")
    return normalized


def _readDotEnv(envPath: Path) -> dict[str, str]:
    """Parse key=value pairs from a local .env file using stdlib only."""
    if not envPath.is_file():
        return {}
    parsed: dict[str, str] = {}
    for rawLine in envPath.read_text(encoding="utf-8").splitlines():
        line = rawLine.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            parsed[key] = value
    return parsed


def loadConfig(repoRootOverride: Path | None = None, loadDotEnv: bool = True) -> AppConfig:
    """Load configuration from OS env (with optional .env fallback) and resolve paths."""
    envRoot = os.getenv("INTRA_RAG_ROOT", "").strip()
    if repoRootOverride is not None:
        repoRoot = repoRootOverride.resolve()
    elif envRoot:
        repoRoot = Path(envRoot).expanduser().resolve()
    else:
        repoRoot = Path(__file__).resolve().parents[2]

    dotEnv = _readDotEnv(repoRoot / ".env") if loadDotEnv else {}

    def getSetting(name: str, default: str = "") -> str:
        if name in os.environ:
            return os.environ[name]
        return dotEnv.get(name, default)

    dataDir = repoRoot / "data"
    rawDbPath = getSetting("SQLITE_DB_PATH").strip()
    if rawDbPath:
        candidateDb = Path(rawDbPath).expanduser()
        sqliteDbPath = candidateDb if candidateDb.is_absolute() else (repoRoot / candidateDb).resolve()
    else:
        sqliteDbPath = dataDir / "processed" / "intraRag.db"

    return AppConfig(
        repoRoot=repoRoot,
        dataRawDir=dataDir / "raw",
        dataProcessedDir=dataDir / "processed",
        dataCacheDir=dataDir / "cache",
        dataArtifactsDir=dataDir / "artifacts",
        sqliteDbPath=sqliteDbPath,
        aiEmbeddingApiKey=getSetting("AI_EMBEDDING_API_KEY"),
        aiEmbeddingUrl=getSetting("AI_EMBEDDING_URL"),
        aiChatApiKey=getSetting("AI_CHAT_API_KEY"),
        aiChatUrl=getSetting("AI_CHAT_URL"),
        embeddingModel=getSetting("EMBEDDING_MODEL").strip() or DEFAULT_EMBEDDING_MODEL,
        chatModel=getSetting("CHAT_MODEL").strip() or DEFAULT_CHAT_MODEL,
        bizinfoApiKey=getSetting("BIZINFO_API_KEY"),
        dataGoKrServiceKey=getSetting("DATA_GO_KR_SERVICE_KEY"),
        evalMode=_parseBool(getSetting("EVAL_MODE") or None, default=False),
        embeddingDim=_parseOptionalPositiveInt(getSetting("EMBEDDING_DIM")),
        reasoningEffort=_parseOptionalReasoningEffort(getSetting("REASONING_EFFORT")),
    )
