"""Chat request/response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A reference back to the source chunk that supported part of the answer."""

    document_id: str
    filename: str
    page: int | None = Field(
        default=None, description="1-based page number when available."
    )
    chunk_id: str
    score: float = Field(..., description="Final rerank/retrieval score for this chunk.")
    snippet: str = Field(..., description="Short excerpt of the source chunk.")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Inbound chat payload."""

    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(
        default=None,
        description="Conversation handle. Omit to start a new session.",
    )
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional filter: restrict retrieval to these document ids.",
    )
    stream: bool = Field(
        default=False,
        description="If true, response is streamed as SSE events.",
    )


class ChatResponse(BaseModel):
    """Final non-streaming chat answer."""

    session_id: str
    answer: str
    citations: list[Citation]
    used_documents: list[str] = Field(
        default_factory=list,
        description="Distinct document ids that contributed to the answer.",
    )
    no_context: bool = Field(
        default=False,
        description="True if no relevant chunks were found; answer is a polite refusal.",
    )
