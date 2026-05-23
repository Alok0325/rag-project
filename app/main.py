"""FastAPI application factory.

- Configures structured logging
- Builds long-lived services in the `lifespan` and pins them onto `app.state`
- Installs CORS + request-id middleware
- Wires exception handlers and routers
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api import chat as chat_router
from app.api import health as health_router
from app.api import upload as upload_router
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppError,
    app_error_handler,
    unhandled_exception_handler,
)
from app.core.logging import configure_logging
from app.core.request_context import set_request_id
from app.services.document_processor import DocumentProcessor
from app.services.embeddings import build_embedding_provider
from app.services.hybrid_search import HybridSearcher
from app.services.llm import build_llm_provider
from app.services.memory import ConversationMemory
from app.services.rag_pipeline import RAGPipeline
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build all long-lived services once at startup, tear down on shutdown."""
    settings: Settings = get_settings()
    configure_logging(settings.log_level)
    logger.info(
        "app_starting",
        extra={
            "version": __version__,
            "env": settings.app_env,
            "llm_provider": settings.llm_provider,
            "embedding_provider": settings.embedding_provider,
        },
    )

    embeddings = build_embedding_provider(settings)
    vector_store = VectorStore(settings, embeddings)
    hybrid = HybridSearcher(vector_store, rrf_k=settings.rrf_k)
    hybrid.rebuild()  # warm from any persisted Chroma data
    reranker = CrossEncoderReranker(settings.reranker_model)
    llm = build_llm_provider(settings)
    memory = ConversationMemory(max_turns=settings.memory_max_turns)
    document_processor = DocumentProcessor(settings)
    pipeline = RAGPipeline(
        settings=settings,
        vector_store=vector_store,
        hybrid=hybrid,
        reranker=reranker,
        llm=llm,
        memory=memory,
    )

    app.state.settings = settings
    app.state.embeddings = embeddings
    app.state.vector_store = vector_store
    app.state.hybrid = hybrid
    app.state.reranker = reranker
    app.state.llm = llm
    app.state.memory = memory
    app.state.document_processor = document_processor
    app.state.pipeline = pipeline

    logger.info("app_ready")
    try:
        yield
    finally:
        logger.info("app_shutting_down")


def create_app() -> FastAPI:
    """Application factory — testable and composable."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=(
            "Production-ready RAG service: upload PDFs, ask grounded questions, "
            "get cited answers with conversation memory."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        """Stamp every request with an id and log timings."""
        incoming = request.headers.get("x-request-id")
        rid = set_request_id(incoming)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.exception(
                "request_failed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "elapsed_ms": round(elapsed_ms, 2),
                },
            )
            raise
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = rid
        logger.info(
            "request_completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "elapsed_ms": round(elapsed_ms, 2),
            },
        )
        return response

    # Exception handlers
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    # Routers
    app.include_router(health_router.router)
    app.include_router(upload_router.router)
    app.include_router(chat_router.router)

    # Static SPA — mounted last so all API routes win.
    # `html=True` serves index.html for `/` and unknown paths (SPA fallback).
    web_dir = Path(__file__).parent / "web"
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


app = create_app()
