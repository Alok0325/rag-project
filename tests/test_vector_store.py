"""Tests for the ChromaDB-backed vector store."""

from __future__ import annotations

from datetime import datetime, timezone

from app.core.config import Settings
from app.services.document_processor import Chunk
from app.services.vector_store import VectorStore
from tests.conftest import FakeEmbeddings


def _settings(tmp_path) -> Settings:
    return Settings(
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection="test_docs",
        embedding_provider="sentence-transformers",
        llm_provider="openai",
        openai_api_key="sk-test",
    )


def _chunk(text: str, doc_id: str = "doc-1", page: int = 1) -> Chunk:
    import uuid
    return Chunk(
        chunk_id=uuid.uuid4().hex,
        document_id=doc_id,
        filename=f"{doc_id}.pdf",
        page=page,
        text=text,
    )


def test_add_and_search_roundtrip(tmp_path):
    vs = VectorStore(_settings(tmp_path), FakeEmbeddings())
    chunks = [
        _chunk("Revenue grew 12% in Q3 driven by EMEA expansion."),
        _chunk("Operating margin fell slightly due to FX headwinds."),
        _chunk("The company hired 300 engineers across all regions."),
    ]
    vs.add_chunks(chunks)
    assert vs.count() == 3

    hits = vs.search("revenue growth", top_k=2)
    assert len(hits) == 2
    assert all(h.document_id == "doc-1" for h in hits)
    assert all(0.0 <= h.score <= 1.0 for h in hits)


def test_document_filter(tmp_path):
    vs = VectorStore(_settings(tmp_path), FakeEmbeddings())
    vs.add_chunks([_chunk("Apples are red.", doc_id="A"), _chunk("Bananas are yellow.", doc_id="B")])

    hits = vs.search("fruit color", top_k=5, document_ids=["A"])
    assert len(hits) == 1
    assert hits[0].document_id == "A"


def test_delete_document_removes_chunks(tmp_path):
    vs = VectorStore(_settings(tmp_path), FakeEmbeddings())
    vs.add_chunks([_chunk("X", doc_id="X"), _chunk("Y", doc_id="Y")])
    assert vs.count() == 2
    vs.delete_document("X")
    assert vs.count() == 1
    docs = {d["document_id"] for d in vs.list_documents()}
    assert docs == {"Y"}
