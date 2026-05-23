"""Document upload endpoints."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Response, UploadFile

from app.api.deps import (
    get_document_processor,
    get_hybrid,
    get_vector_store,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    PayloadTooLargeError,
    UnsupportedFileError,
    ValidationError,
)
from app.core.security import require_api_key
from app.models.document import (
    DocumentListResponse,
    DocumentSummary,
    UploadedDocument,
    UploadResponse,
)
from app.services.document_processor import DocumentProcessor
from app.services.hybrid_search import HybridSearcher
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["documents"], dependencies=[Depends(require_api_key)])


@router.post(
    "/upload",
    response_model=UploadResponse,
    summary="Upload one or more PDF documents",
)
async def upload_documents(
    files: list[UploadFile] = File(..., description="One or more .pdf files"),
    processor: DocumentProcessor = Depends(get_document_processor),
    vs: VectorStore = Depends(get_vector_store),
    hybrid: HybridSearcher = Depends(get_hybrid),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    """Parse, chunk, embed, and persist the uploaded PDFs.

    Each file is processed independently — one bad file doesn't fail the batch.
    """
    if not files:
        raise ValidationError("No files provided.")

    out: list[UploadedDocument] = []
    for f in files:
        out.append(await _ingest_single(f, processor, vs, settings))

    # Rebuild BM25 index once at the end so it stays consistent with Chroma.
    hybrid.rebuild()
    return UploadResponse(documents=out)


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List indexed documents",
)
async def list_documents(
    vs: VectorStore = Depends(get_vector_store),
) -> DocumentListResponse:
    docs = vs.list_documents()
    summaries = [
        DocumentSummary(
            document_id=d["document_id"],
            filename=d["filename"],
            pages=int(d["pages"]),
            chunks=int(d["chunks"]),
            uploaded_at=datetime.now(tz=timezone.utc),
        )
        for d in docs
    ]
    return DocumentListResponse(documents=summaries, total=len(summaries))


@router.delete(
    "/documents/{document_id}",
    status_code=204,
    response_class=Response,
    summary="Delete a document and all its chunks",
)
async def delete_document(
    document_id: str,
    vs: VectorStore = Depends(get_vector_store),
    hybrid: HybridSearcher = Depends(get_hybrid),
):
    vs.delete_document(document_id)
    hybrid.rebuild()
    return Response(status_code=204)


# ---------- helpers ----------

async def _ingest_single(
    f: UploadFile,
    processor: DocumentProcessor,
    vs: VectorStore,
    settings: Settings,
) -> UploadedDocument:
    """Read, validate, parse, chunk, and persist a single uploaded PDF."""
    filename = f.filename or "unnamed.pdf"

    data = await f.read()
    size = len(data)
    if size == 0:
        raise ValidationError(f"File '{filename}' is empty.")
    if size > settings.max_upload_size_bytes:
        raise PayloadTooLargeError(
            f"File '{filename}' exceeds the {settings.max_upload_size_mb} MB limit."
        )

    lower = filename.lower()
    if not any(lower.endswith(ext) for ext in settings.allowed_extensions_list):
        raise UnsupportedFileError(
            f"Unsupported extension for '{filename}'. "
            f"Allowed: {', '.join(settings.allowed_extensions_list)}"
        )

    parsed = processor.parse_pdf(filename=filename, data=data)
    chunks = processor.chunk(parsed)
    if not chunks:
        return UploadedDocument(
            document_id=parsed.document_id,
            filename=parsed.filename,
            pages=len(parsed.pages),
            chunks=0,
            size_bytes=parsed.size_bytes,
            uploaded_at=parsed.uploaded_at,
            status="empty",
        )

    vs.add_chunks(chunks)
    logger.info(
        "document_indexed",
        extra={
            "document_id": parsed.document_id,
            "file": parsed.filename,
            "chunks": len(chunks),
            "bytes": parsed.size_bytes,
        },
    )
    return UploadedDocument(
        document_id=parsed.document_id,
        filename=parsed.filename,
        pages=len(parsed.pages),
        chunks=len(chunks),
        size_bytes=parsed.size_bytes,
        uploaded_at=parsed.uploaded_at,
        status="indexed",
    )
