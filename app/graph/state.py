"""Shared state for the LangGraph RAG workflow."""

from __future__ import annotations

from typing import TypedDict

from app.services.vector_store import RetrievedChunk


class RAGState(TypedDict, total=False):
    """State that flows through every node in the graph."""

    # Inputs
    question: str
    session_id: str
    document_ids: list[str] | None

    # Intermediates
    rewritten_query: str
    retrieved: list[RetrievedChunk]
    reranked: list[RetrievedChunk]
    no_context: bool

    # Output
    answer: str
