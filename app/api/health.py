"""Health/liveness endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app import __version__
from app.api.deps import get_vector_store
from app.core.config import Settings, get_settings
from app.models.common import HealthResponse
from app.services.vector_store import VectorStore

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health")
def health(
    settings: Settings = Depends(get_settings),
    vs: VectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Return the current process status and configured providers.

    Intentionally cheap — fine for a k8s liveness probe.
    """
    try:
        indexed = vs.count()
    except Exception:
        indexed = -1
    return HealthResponse(
        status="ok",
        version=__version__,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        documents_indexed=indexed,
    )
