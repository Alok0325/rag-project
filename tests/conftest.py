"""Shared pytest fixtures.

We swap real embeddings/LLM with fakes so tests are fast, deterministic, and
network-free. The vector store remains the real ChromaDB (in an ephemeral dir)
so we exercise the real query path.

Settings overrides are driven via environment variables + `get_settings.cache_clear()`
so they reach every caller — `from ... import get_settings` captures a reference
to the decorated function object, so clearing its cache is the right hook.
"""

from __future__ import annotations

import hashlib
import os
from typing import AsyncIterator

import pytest
from fastapi.testclient import TestClient

# Ensure tests never hit a real LLM provider by default.
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")
os.environ.setdefault("EMBEDDING_PROVIDER", "sentence-transformers")
os.environ.setdefault("AUTH_ENABLED", "false")
os.environ.setdefault("RERANK_ENABLED", "false")
os.environ.setdefault("HYBRID_SEARCH_ENABLED", "true")


# ---------- fakes ----------

class FakeEmbeddings:
    """Deterministic hash-based embeddings — no network, no model load."""

    DIM = 32

    @property
    def dimension(self) -> int:
        return self.DIM

    def _embed(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        return [(b - 128) / 128.0 for b in h[: self.DIM]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    """Returns a canned answer; lets us assert on shape, not LLM behaviour."""

    async def generate(self, *, system: str, user: str) -> str:
        return f"ANSWER: based on the provided context ({len(user)} chars)"

    async def astream(self, *, system: str, user: str) -> AsyncIterator[str]:
        for token in ["ANSWER", ": ", "streamed", " ", "ok"]:
            yield token


# ---------- fixtures ----------

@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Force settings to use an ephemeral Chroma dir + safe test defaults."""
    from app.core.config import get_settings

    persist = tmp_path / "chroma"
    persist.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(persist))
    monkeypatch.setenv("CHROMA_COLLECTION", "test_docs")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("RERANK_ENABLED", "false")
    monkeypatch.setenv("HYBRID_SEARCH_ENABLED", "true")

    get_settings.cache_clear()
    s = get_settings()
    yield s
    get_settings.cache_clear()


@pytest.fixture
def client(settings, monkeypatch):
    """A TestClient with fake embedding + LLM providers wired into the app."""
    import app.main as main_mod

    monkeypatch.setattr(main_mod, "build_embedding_provider", lambda _s: FakeEmbeddings())
    monkeypatch.setattr(main_mod, "build_llm_provider", lambda _s: FakeLLM())

    app = main_mod.create_app()
    with TestClient(app) as c:
        yield c
