"""Runtime configuration. Everything comes from environment variables (or .env).

No secrets live in code. See .env.example for the full list.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("SHERLOCK_DATA_DIR", "var")).resolve())
    db_url: str = ""
    base_url: str = os.getenv("SHERLOCK_BASE_URL", "http://localhost:8000")

    # Uploads
    max_upload_mb: int = _int("SHERLOCK_MAX_UPLOAD_MB", 2048)
    allow_unknown_types: bool = _bool("SHERLOCK_ALLOW_UNKNOWN_TYPES", False)
    clamav_host: str = os.getenv("SHERLOCK_CLAMAV_HOST", "")      # e.g. "localhost:3310"
    # Email attachments and ZIP members become evidence items of their own (with size/zip-bomb limits)
    expand_containers: bool = _bool("SHERLOCK_EXPAND_CONTAINERS", True)

    # LLM. "auto" = use the provider if it is reachable/configured; "off" = rule-based only.
    llm_mode: str = os.getenv("SHERLOCK_LLM", "auto")
    llm_provider: str = os.getenv("SHERLOCK_LLM_PROVIDER", "ollama")     # ollama | openai_compat | anthropic
    model: str = os.getenv("SHERLOCK_MODEL", "claude-opus-5-5")           # anthropic only
    llm_effort: str = os.getenv("SHERLOCK_LLM_EFFORT", "medium")         # anthropic only

    # Ollama (local, free)
    ollama_url: str = os.getenv("SHERLOCK_OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("SHERLOCK_OLLAMA_MODEL", "llama3.2:3b")
    ollama_vision_model: str = os.getenv("SHERLOCK_OLLAMA_VISION_MODEL", "")  # e.g. gemma3:4b, qwen2.5vl:7b
    ollama_embed_model: str = os.getenv("SHERLOCK_OLLAMA_EMBED_MODEL", "bge-m3")
    ollama_num_ctx: int = _int("SHERLOCK_OLLAMA_NUM_CTX", 8192)
    ollama_timeout_s: int = _int("SHERLOCK_OLLAMA_TIMEOUT", 900)
    ollama_num_predict: int = _int("SHERLOCK_OLLAMA_NUM_PREDICT", 2048)   # max output tokens per call

    # OpenAI-compatible hosted APIs (Groq, Gemini, Cerebras, OpenRouter, Mistral, ...)
    openai_preset: str = os.getenv("SHERLOCK_OPENAI_PRESET", "")       # gemini|groq|cerebras|openrouter|mistral
    openai_base_url: str = os.getenv("SHERLOCK_OPENAI_BASE_URL", "")   # overrides the preset's URL
    openai_api_key: str = os.getenv("SHERLOCK_OPENAI_API_KEY", "")
    openai_model: str = os.getenv("SHERLOCK_OPENAI_MODEL", "")
    openai_vision_model: str = os.getenv("SHERLOCK_OPENAI_VISION_MODEL", "")  # empty = no image analysis
    openai_json_mode: str = os.getenv("SHERLOCK_OPENAI_JSON_MODE", "json_schema")  # json_schema|json_object|none
    openai_max_tokens: int = _int("SHERLOCK_OPENAI_MAX_TOKENS", 4096)
    openai_rpm: int = _int("SHERLOCK_OPENAI_RPM", 0)   # client-side requests/minute cap (0 = unlimited)
    openai_tpm: int = _int("SHERLOCK_OPENAI_TPM", 0)   # client-side tokens/minute budget (0 = unlimited)
    openai_chunk_chars: int = _int("SHERLOCK_OPENAI_CHUNK_CHARS", 12000)  # evidence text per request

    # Speed. Files analysed at the same time within one agent (0 = auto: 1 for local Ollama,
    # which runs one request at a time anyway, else 3). Model answers are cached on disk by
    # request content, so re-running an unchanged case does not call the model again.
    analysis_workers: int = _int("SHERLOCK_ANALYSIS_WORKERS", 0)
    llm_cache: bool = _bool("SHERLOCK_LLM_CACHE", True)

    # Media
    video_frame_interval_s: float = float(os.getenv("SHERLOCK_VIDEO_FRAME_INTERVAL", "5"))
    video_max_frames: int = _int("SHERLOCK_VIDEO_MAX_FRAMES", 12)
    asr_model: str = os.getenv("SHERLOCK_ASR_MODEL", "base")     # faster-whisper model size

    # Search
    embeddings: str = os.getenv("SHERLOCK_EMBEDDINGS", "hashing")  # hashing | ollama | fastembed

    # Jobs
    embedded_worker: bool = _bool("SHERLOCK_EMBEDDED_WORKER", True)
    agent_retries: int = _int("SHERLOCK_AGENT_RETRIES", 2)

    # Auth
    open_registration: bool = _bool("SHERLOCK_OPEN_REGISTRATION", False)
    session_hours: int = _int("SHERLOCK_SESSION_HOURS", 12)
    secure_cookies: bool = _bool("SHERLOCK_SECURE_COOKIES", False)

    # Review gate: findings below this are labelled "unverified"
    min_confidence: float = float(os.getenv("SHERLOCK_MIN_CONFIDENCE", "0.5"))

    def __post_init__(self):
        if not self.db_url:
            self.db_url = os.getenv("SHERLOCK_DB_URL", f"sqlite:///{self.data_dir / 'sherlock.db'}")

    @property
    def objects_dir(self) -> Path:
        return self.data_dir / "objects"

    @property
    def derived_dir(self) -> Path:
        return self.data_dir / "derived"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.objects_dir, self.derived_dir, self.tmp_dir):
            d.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings


def set_settings(s: Settings) -> None:
    """Used by tests and the CLI to point at an isolated data directory."""
    global _settings
    s.ensure_dirs()
    _settings = s
