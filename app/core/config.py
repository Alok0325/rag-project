"""Centralised application configuration.

Single source of truth — every other module reads settings via `get_settings()`
so values are validated once at startup and can be dependency-overridden in tests.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- App ----
    app_name: str = "AI Document Assistant"
    app_env: Literal["development", "production"] = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    # ---- Security ----
    api_keys: str = ""  # comma-separated
    auth_enabled: bool = False

    # ---- LLM ----
    llm_provider: Literal["openai", "ollama"] = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    openai_api_key: str = ""
    openai_base_url: str = ""

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # ---- Embeddings ----
    embedding_provider: Literal["openai", "sentence-transformers"] = (
        "sentence-transformers"
    )
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ---- Vector store ----
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "documents"

    # ---- Chunking ----
    chunk_size: int = 800
    chunk_overlap: int = 100

    # ---- Retrieval ----
    retrieval_top_k: int = 8
    rerank_top_k: int = 4
    rerank_enabled: bool = True
    hybrid_search_enabled: bool = True
    rrf_k: int = 60

    # ---- Reranker ----
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ---- Memory ----
    memory_max_turns: int = 6

    # ---- Upload ----
    max_upload_size_mb: int = 25
    allowed_file_extensions: str = ".pdf"

    # ---- CORS ----
    cors_origins: str = "*"

    # ---------- helpers ----------

    @property
    def api_keys_list(self) -> list[str]:
        """Parsed API keys as a list (skips blanks)."""
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def allowed_extensions_list(self) -> list[str]:
        return [e.strip().lower() for e in self.allowed_file_extensions.split(",") if e.strip()]

    @property
    def cors_origins_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_must_be_lt_size(cls, v: int, info) -> int:
        size = info.data.get("chunk_size", 800)
        if v >= size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance (cached for the process)."""
    return Settings()
