"""Tests for the document processor's chunking behaviour."""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.exceptions import EmptyDocumentError, UnsupportedFileError
from app.services.document_processor import DocumentProcessor, ParsedDocument
from datetime import datetime, timezone


def _settings(chunk_size=200, overlap=20) -> Settings:
    return Settings(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        embedding_provider="sentence-transformers",
        llm_provider="openai",
        openai_api_key="sk-test",
    )


def test_chunks_carry_page_provenance():
    proc = DocumentProcessor(_settings(chunk_size=120, overlap=20))
    doc = ParsedDocument(
        document_id="doc-1",
        filename="a.pdf",
        pages=["Sentence one. Sentence two." * 5, "Page two content " * 10],
        size_bytes=1234,
        uploaded_at=datetime.now(tz=timezone.utc),
    )
    chunks = proc.chunk(doc)

    assert chunks, "Expected at least one chunk"
    assert {c.page for c in chunks} == {1, 2}
    assert all(c.document_id == "doc-1" for c in chunks)
    assert all(c.filename == "a.pdf" for c in chunks)
    assert all(c.text.strip() for c in chunks)


def test_rejects_unsupported_extension():
    proc = DocumentProcessor(_settings())
    with pytest.raises(UnsupportedFileError):
        proc.parse_pdf(filename="notes.docx", data=b"%PDF-1.4 fake")


def test_rejects_empty_bytes():
    proc = DocumentProcessor(_settings())
    with pytest.raises(EmptyDocumentError):
        proc.parse_pdf(filename="empty.pdf", data=b"")


def test_chunking_skips_blank_pages():
    proc = DocumentProcessor(_settings(chunk_size=100, overlap=10))
    doc = ParsedDocument(
        document_id="doc-2",
        filename="b.pdf",
        pages=["", "   ", "Real content here."],
        size_bytes=10,
        uploaded_at=datetime.now(tz=timezone.utc),
    )
    chunks = proc.chunk(doc)
    assert all(c.page == 3 for c in chunks)
