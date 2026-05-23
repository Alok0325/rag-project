"""Cross-encoder reranker.

Cross-encoders re-score (query, candidate) pairs and significantly outperform
bi-encoders for the final ranking step. The model loads lazily — the first
call pays the warm-up cost, every call after is cheap.
"""

from __future__ import annotations

import logging
import threading

from app.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Reranks retrieved chunks using a sentence-transformers cross-encoder."""

    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self._model_name)
                logger.info(
                    "reranker_loaded", extra={"model": self._model_name}
                )
            except Exception as e:
                logger.error("reranker_load_failed", extra={"err": str(e)})
                raise

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return the top-k candidates after cross-encoder rescoring."""
        if not candidates or top_k <= 0:
            return []
        try:
            self._ensure_loaded()
            pairs = [(query, c.text) for c in candidates]
            scores = self._model.predict(pairs)  # type: ignore[union-attr]
            scored = list(zip(scores, candidates))
            scored.sort(key=lambda p: float(p[0]), reverse=True)
            top = scored[:top_k]
            return [
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    filename=c.filename,
                    page=c.page,
                    text=c.text,
                    score=float(s),
                )
                for s, c in top
            ]
        except Exception as e:
            # Never let rerank break the pipeline — degrade gracefully.
            logger.warning("rerank_failed_falling_back", extra={"err": str(e)})
            return candidates[:top_k]
