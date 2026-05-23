"""Embedding provider abstraction.

A thin Protocol so the rest of the system depends on `EmbeddingProvider`
rather than a concrete library. Lets us run free with `sentence-transformers`
or paid with OpenAI by flipping one env var.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from app.core.config import Settings
from app.core.exceptions import EmbeddingProviderError

logger = logging.getLogger(__name__)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal contract every embedding backend must satisfy."""

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


# ---------- OpenAI ----------

class OpenAIEmbeddings:
    """OpenAI embeddings via the langchain-openai adapter."""

    def __init__(self, *, model: str, api_key: str, base_url: str | None = None):
        if not api_key:
            raise EmbeddingProviderError("OPENAI_API_KEY is required for OpenAI embeddings.")
        try:
            from langchain_openai import OpenAIEmbeddings as _LCEmb

            kwargs = {"model": model, "api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self._impl = _LCEmb(**kwargs)
        except Exception as e:
            raise EmbeddingProviderError(f"Failed to init OpenAI embeddings: {e}") from e
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = len(self.embed_query("dimension probe"))
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._impl.embed_documents(texts)
        except Exception as e:
            raise EmbeddingProviderError(f"OpenAI embed_documents failed: {e}") from e

    def embed_query(self, text: str) -> list[float]:
        try:
            return self._impl.embed_query(text)
        except Exception as e:
            raise EmbeddingProviderError(f"OpenAI embed_query failed: {e}") from e


# ---------- Local (sentence-transformers) ----------

class SentenceTransformersEmbeddings:
    """Local embeddings; CPU-friendly, no network required at inference time."""

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
        except Exception as e:
            raise EmbeddingProviderError(
                f"Failed to load sentence-transformers model '{model_name}': {e}"
            ) from e
        self._dimension = int(self._model.get_sentence_embedding_dimension())

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            arr = self._model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return arr.tolist()
        except Exception as e:
            raise EmbeddingProviderError(f"Local embed_documents failed: {e}") from e

    def embed_query(self, text: str) -> list[float]:
        try:
            arr = self._model.encode(
                [text],
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return arr[0].tolist()
        except Exception as e:
            raise EmbeddingProviderError(f"Local embed_query failed: {e}") from e


# ---------- Factory ----------

def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Construct the configured embedding provider."""
    provider = settings.embedding_provider.lower()
    logger.info(
        "embedding_provider_init",
        extra={"provider": provider, "model": settings.embedding_model},
    )
    if provider == "openai":
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url or None,
        )
    if provider == "sentence-transformers":
        return SentenceTransformersEmbeddings(settings.embedding_model)
    raise EmbeddingProviderError(f"Unknown embedding provider: {provider}")
