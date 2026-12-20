"""
Application configuration.

Loads all environment variables from .env (via python-dotenv), applies defaults,
and validates that the selected provider's required fields are present at startup.

Usage:
    from src.config import settings
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the project root (two levels up from this file: src/config.py → root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from the project root.  load_dotenv is a no-op if the file is absent.
load_dotenv(_PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    """All runtime configuration for Personal Dungeon Master."""

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM provider ─────────────────────────────────────────────────────────
    llm_provider: str = "llamacpp"
    """Which LLM backend to use. Only 'llamacpp' is supported; external cloud
    providers are deferred to a later phase (see the final phase in TODO.md)."""

    llamacpp_base_url: str = "http://localhost:8080"
    """Base URL for the llama.cpp server. Required when llm_provider='llamacpp'."""

    dm_model: str = ""
    """
    Model name to use for the DM agent.
    Defaults to empty — when provider is 'llamacpp' and this is unset, the
    model is auto-detected from the running server (or chosen interactively
    if multiple models are available in router mode).
    """

    # ── Rules ─────────────────────────────────────────────────────────────────
    game_edition: str = "5e"
    """Game edition whose rules folder to load (e.g. '5e')."""

    # ── Directories ───────────────────────────────────────────────────────────
    campaigns_dir: Path = _PROJECT_ROOT / "campaigns"
    memory_dir: Path = _PROJECT_ROOT / "memory"
    rules_dir: Path = _PROJECT_ROOT / "rules"

    # ── LLM behaviour ─────────────────────────────────────────────────────────
    dm_temperature: float = 0.8
    max_tokens: int = 1024

    llm_max_retries: int = 3
    """Maximum number of attempts for a single LLM request on transient errors."""

    llm_backoff_base: float = 0.5
    """Base seconds for exponential backoff between LLM retries (delay = base * 2**attempt)."""

    # ── Memory / Graphiti ─────────────────────────────────────────────────────
    session_window: int = 20
    """Number of most-recent messages kept in the short-term session window."""

    embedding_base_url: str = ""
    """Optional base URL for a dedicated llama.cpp embedding server
    (e.g. ``http://localhost:8081``).  Defaults to ``llamacpp_base_url`` when blank."""

    embedding_model: str = "nomic-embed-text"
    """Embedding model name to use for Graphiti entity embeddings."""

    embedding_dim: int = 768
    """Embedding vector dimension. Must match the chosen embedding_model."""

    graphiti_telemetry_enabled: bool = False
    """Whether to send anonymous telemetry to Graphiti/Zep."""

    # ── Contextual compression (Phase F) ─────────────────────────────────────
    compression_enabled: bool = False
    """
    Master switch for Phase F contextual compression.
    Defaults to False so local servers avoid extra per-segment LLM calls.
    Set ``COMPRESSION_ENABLED=true`` to opt in.
    """

    compression_max_passage_tokens: int = 800
    """
    Approximate upper bound on each retrieved segment's length before it is
    sent to the compressor LLM.  Uses a 4-chars-per-token heuristic.
    Reduces the compressor prompt size for very long segments.
    """

    # ── RAPTOR — Phase H ──────────────────────────────────────────────────────
    raptor_enabled: bool = True
    """Master switch for Phase H RAPTOR tree over episode history."""

    raptor_rebuild_every: int = 10
    """Number of turns between automatic RAPTOR tree rebuilds in respond()."""

    raptor_max_clusters: int = 10
    """Maximum number of GMM clusters per tree level."""

    raptor_top_k_retrieval: int = 3
    """Number of RAPTOR nodes to include in get_context() results."""

    # ── MemoRAG — Phase I ─────────────────────────────────────────────────────
    memorag_enabled: bool = True
    """Master switch for Phase I MemoRAG session-end clue generation."""

    memorag_clues_per_session: int = 5
    """Number of memory clues to extract per session via end_of_session()."""

    memorag_top_k: int = 3
    """Number of clues to inject into the retrieval query via augment_query()."""

    # ── Semantic chunking (Phase A) ───────────────────────────────────────────
    chunk_breakpoint_threshold: float = 0.75
    """
    Cosine similarity floor for the semantic chunker.
    Adjacent sentences with similarity below this value trigger a new chunk.
    """

    chunk_min_sentences: int = 3
    """Minimum number of sentences before a semantic split is allowed."""

    chunk_max_sentences: int = 40
    """Maximum number of sentences in a chunk before a forced split."""

    # ── Voice interface (Phase 14) ────────────────────────────────────────────
    tts_voice: str = "af_heart"
    """Kokoro voice persona used for DM speech (e.g. 'af_heart', 'am_michael')."""

    tts_lang_code: str = "a"
    """Kokoro language code ('a' = American English, 'b' = British English)."""

    tts_speed: float = 1.0
    """Playback speed multiplier for synthesised DM speech."""

    stt_model: str = "base"
    """faster-whisper model size for speech-to-text (e.g. 'tiny', 'base', 'small')."""

    stt_device: str = "cpu"
    """Device for the STT model ('cpu' or 'cuda')."""

    stt_compute_type: str = "int8"
    """faster-whisper compute type (e.g. 'int8', 'float16')."""

    voice_sample_rate: int = 16000
    """Microphone capture sample rate (Hz) for speech-to-text."""

    # ── Derived paths (set by validators) ─────────────────────────────────────
    # Not read from env; computed from rules_dir + game_edition.
    rules_edition_dir: Path = _PROJECT_ROOT / "rules" / "5e"

    # ─────────────────────────────────────────────────────────────────────────
    # Validators
    # ─────────────────────────────────────────────────────────────────────────

    @field_validator("llm_provider")
    @classmethod
    def _validate_provider(cls, v: str) -> str:
        v = v.lower().strip()
        if v != "llamacpp":
            raise ValueError(
                f"LLM_PROVIDER must be 'llamacpp', got '{v}'. External cloud "
                "providers are not yet supported — they are planned for a later phase."
            )
        return v

    @field_validator("campaigns_dir", "memory_dir", "rules_dir", mode="before")
    @classmethod
    def _resolve_path(cls, v: object) -> Path:
        p = Path(str(v))
        if not p.is_absolute():
            p = _PROJECT_ROOT / p
        return p.resolve()

    @property
    def effective_embedding_base_url(self) -> str:
        """Return the embedding server base URL, falling back to ``llamacpp_base_url``."""
        return (self.embedding_base_url.strip() or self.llamacpp_base_url).rstrip("/")

    @model_validator(mode="after")
    def _validate_provider_fields(self) -> "Settings":
        """Derive computed paths after the base fields are validated."""
        # Derive the edition-specific rules directory.
        self.rules_edition_dir = (self.rules_dir / self.game_edition).resolve()
        return self


# Module-level singleton — import this everywhere.
settings = Settings()
