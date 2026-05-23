"""Document ingestion: PDF -> clean text -> chunks.

PyMuPDF is preferred (fastest, layout-aware); pypdf is a pure-Python fallback so
the package always installs even when wheels aren't available.
"""

from __future__ import annotations

import io
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings
from app.core.exceptions import EmptyDocumentError, UnsupportedFileError

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Chunk:
    """A single retrievable chunk with provenance back to its source page."""

    chunk_id: str
    document_id: str
    filename: str
    page: int
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    """Result of parsing a PDF — one entry per page."""

    document_id: str
    filename: str
    pages: list[str]  # page index = page_number - 1
    size_bytes: int
    uploaded_at: datetime


class DocumentProcessor:
    """Parse PDFs and split them into chunks with page-level provenance."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ---------- public API ----------

    def parse_pdf(self, *, filename: str, data: bytes) -> ParsedDocument:
        """Extract text from a PDF, one string per page."""
        self._validate_extension(filename)
        if not data:
            raise EmptyDocumentError("Uploaded file is empty.")

        pages = self._extract_pages(data)
        # Strip ws but keep empty pages so page numbers line up.
        cleaned = [self._clean(p) for p in pages]
        if not any(t.strip() for t in cleaned):
            # All pages empty -> probably a scanned/image-only PDF.
            raise EmptyDocumentError(
                "No extractable text in PDF. The file may be scanned/image-only; "
                "OCR is not yet supported."
            )

        return ParsedDocument(
            document_id=uuid.uuid4().hex,
            filename=filename,
            pages=cleaned,
            size_bytes=len(data),
            uploaded_at=datetime.now(tz=timezone.utc),
        )

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        """Split each page into overlapping chunks tagged with page number."""
        chunks: list[Chunk] = []
        for idx, page_text in enumerate(doc.pages, start=1):
            if not page_text.strip():
                continue
            for piece in self._splitter.split_text(page_text):
                piece = piece.strip()
                if not piece:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=uuid.uuid4().hex,
                        document_id=doc.document_id,
                        filename=doc.filename,
                        page=idx,
                        text=piece,
                    )
                )
        logger.info(
            "document_chunked",
            extra={
                "document_id": doc.document_id,
                "file": doc.filename,
                "pages": len(doc.pages),
                "chunks": len(chunks),
            },
        )
        return chunks

    # ---------- helpers ----------

    def _validate_extension(self, filename: str) -> None:
        allowed = self._settings.allowed_extensions_list
        lower = filename.lower()
        if not any(lower.endswith(ext) for ext in allowed):
            raise UnsupportedFileError(
                f"Unsupported file extension. Allowed: {', '.join(allowed)}"
            )

    @staticmethod
    def _clean(text: str) -> str:
        text = text.replace("\x00", "")
        text = _WHITESPACE_RE.sub(" ", text)
        text = _MULTI_NEWLINE_RE.sub("\n\n", text)
        return text.strip()

    @staticmethod
    def _extract_pages(data: bytes) -> list[str]:
        """Try PyMuPDF first; on failure fall back to pypdf."""
        try:
            import fitz  # PyMuPDF

            pages: list[str] = []
            with fitz.open(stream=data, filetype="pdf") as pdf:
                for page in pdf:
                    pages.append(page.get_text("text") or "")
            return pages
        except Exception as e:  # noqa: BLE001 — broad on purpose; fall through to pypdf
            logger.warning(
                "pymupdf_failed_falling_back_to_pypdf", extra={"err": str(e)}
            )

        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            return [(page.extract_text() or "") for page in reader.pages]
        except Exception as e:
            raise EmptyDocumentError(f"Failed to parse PDF: {e}") from e
