"""Tests for the end-to-end RAG pipeline (without FastAPI)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from app.core.config import Settings
from app.services.document_processor import Chunk
from app.services.hybrid_search import HybridSearcher
from app.services.memory import ConversationMemory
from app.services.rag_pipeline import NO_CONTEXT_REPLY, RAGPipeline
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import VectorStore
from tests.conftest import FakeEmbeddings, FakeLLM


def _settings(tmp_path) -> Settings:
    return Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection="test_pipeline",
        embedding_provider="sentence-transformers",
        llm_provider="openai",
        openai_api_key="sk-test",
        rerank_enabled=False,
        hybrid_search_enabled=True,
    )


def _build(tmp_path):
    settings = _settings(tmp_path)
    emb = FakeEmbeddings()
    vs = VectorStore(settings, emb)
    hybrid = HybridSearcher(vs, rrf_k=settings.rrf_k)
    reranker = CrossEncoderReranker(settings.reranker_model)  # not loaded
    llm = FakeLLM()
    memory = ConversationMemory(max_turns=settings.memory_max_turns)
    pipeline = RAGPipeline(
        settings=settings,
        vector_store=vs,
        hybrid=hybrid,
        reranker=reranker,
        llm=llm,
        memory=memory,
    )
    return pipeline, vs, hybrid, memory


def _seed(vs, hybrid):
    import uuid
    chunks = [
        Chunk(uuid.uuid4().hex, "doc-A", "report.pdf", 1,
              "Quarterly revenue grew 12% in Q3 driven by EMEA expansion."),
        Chunk(uuid.uuid4().hex, "doc-A", "report.pdf", 2,
              "Operating expenses rose 4% year-over-year."),
    ]
    vs.add_chunks(chunks)
    hybrid.rebuild()


def test_no_context_returns_polite_refusal(tmp_path):
    pipeline, _, _, _ = _build(tmp_path)
    # Vector store is empty -> no_context path.
    result = asyncio.run(
        pipeline.answer(question="What is revenue?", session_id="s1")
    )
    assert result.no_context is True
    assert result.answer == NO_CONTEXT_REPLY
    assert result.citations == []


def test_happy_path_returns_answer_and_citations(tmp_path):
    pipeline, vs, hybrid, _ = _build(tmp_path)
    _seed(vs, hybrid)
    result = asyncio.run(
        pipeline.answer(question="revenue", session_id="s1")
    )
    assert result.no_context is False
    assert result.answer.startswith("ANSWER:")
    assert result.citations, "Expected at least one citation"
    assert all(c.document_id == "doc-A" for c in result.citations)
    assert "doc-A" in result.used_documents


def test_memory_is_updated(tmp_path):
    pipeline, vs, hybrid, memory = _build(tmp_path)
    _seed(vs, hybrid)
    asyncio.run(pipeline.answer(question="revenue?", session_id="s9"))
    turns = memory.get("s9")
    assert [t.role for t in turns] == ["user", "assistant"]


def test_streaming_yields_events(tmp_path):
    pipeline, vs, hybrid, _ = _build(tmp_path)
    _seed(vs, hybrid)

    async def collect():
        events = []
        async for ev in pipeline.astream(question="revenue", session_id="s2"):
            events.append(ev["event"])
        return events

    events = asyncio.run(collect())
    assert events[0] == "citations"
    assert "token" in events
    assert events[-1] == "done"
