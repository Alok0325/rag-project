"""Schemas for document upload and management."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class UploadedDocument(BaseModel):
    """Metadata returned for a single ingested document."""

    document_id: str = Field(..., description="Stable id used to filter/cite chunks.")
    filename: str
    pages: int
    chunks: int
    size_bytes: int
    uploaded_at: datetime
    status: Literal["indexed", "empty", "failed"] = "indexed"


class UploadResponse(BaseModel):
    """Response for `POST /upload`. Always returns a list (even for one file)."""

    documents: list[UploadedDocument]


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
    uploaded_at: datetime


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]
    total: int
