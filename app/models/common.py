"""Shared response/error envelopes."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Minimal liveness/readiness payload."""

    status: str = Field(..., examples=["ok"])
    version: str
    llm_provider: str
    embedding_provider: str
    documents_indexed: int


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    detail: object | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
