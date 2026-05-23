"""Domain exceptions and FastAPI exception handlers.

Services raise domain exceptions; the API layer's handlers translate them into
typed JSON error responses so clients have a stable contract.
"""

from __future__ import annotations

import logging

from fastapi import Request, status
from fastapi.responses import JSONResponse

from app.core.request_context import get_request_id

logger = logging.getLogger(__name__)


# ---------- Base ----------

class AppError(Exception):
    """Base class for all domain errors raised by the application."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(self, message: str, *, detail: object | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail


# ---------- 4xx ----------

class ValidationError(AppError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "validation_error"


class UnauthorizedError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    code = "unauthorized"


class NotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "not_found"


class PayloadTooLargeError(AppError):
    status_code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    code = "payload_too_large"


class UnsupportedFileError(AppError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    code = "unsupported_file"


class EmptyDocumentError(AppError):
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    code = "empty_document"


# ---------- 5xx ----------

class LLMProviderError(AppError):
    status_code = status.HTTP_502_BAD_GATEWAY
    code = "llm_provider_error"


class EmbeddingProviderError(AppError):
    status_code = status.HTTP_502_BAD_GATEWAY
    code = "embedding_provider_error"


class VectorStoreError(AppError):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    code = "vector_store_error"


# ---------- handlers ----------

def _error_response(exc: AppError) -> JSONResponse:
    body = {
        "error": {
            "code": exc.code,
            "message": exc.message,
            "request_id": get_request_id(),
        }
    }
    if exc.detail is not None:
        body["error"]["detail"] = exc.detail
    return JSONResponse(status_code=exc.status_code, content=body)


async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    """Convert any AppError into a structured JSON error response."""
    log_fn = logger.warning if exc.status_code < 500 else logger.error
    log_fn(
        "app_error",
        extra={"code": exc.code, "status": exc.status_code, "detail": exc.detail},
    )
    return _error_response(exc)


async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    """Last-resort handler: never leak a raw traceback to the client."""
    logger.exception("unhandled_exception", extra={"exc_type": type(exc).__name__})
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": "An unexpected error occurred.",
                "request_id": get_request_id(),
            }
        },
    )
