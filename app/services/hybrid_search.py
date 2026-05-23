"""Hybrid search: BM25 (lexical) + dense (vector) fused with Reciprocal Rank Fusion.

The BM25 index is a thin shadow of the Chroma collection — rebuilt on upload
so it never drifts. RRF is parameter-light and robust to score-scale mismatch
between the two retrievers.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Iterable

from rank_bm25 import BM25Okapi

from app.services.vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridSearcher:
    """Combines BM25 keyword retrieval with dense vector retrieval via RRF."""

    def __init__(self, vector_store: VectorStore, *, rrf_k: int = 60):
        self._vs = vector_store
        self._rrf_k = rrf_k
        self._lock = threading.Lock()
        self._bm25: BM25Okapi | None = None
        self._corpus: list[RetrievedChunk] = []

    # ---------- index lifecycle ----------

    def rebuild(self) -> None:
        """Rebuild the BM25 index from the current Chroma corpus."""
        chunks = self._vs.all_chunks()
        with self._lock:
            self._corpus = chunks
            if not chunks:
                self._bm25 = None
                return
            tokenized = [_tokenize(c.text) for c in chunks]
            self._bm25 = BM25Okapi(tokenized)
        logger.info("hybrid_index_rebuilt", extra={"corpus_size": len(chunks)})

    # ---------- search ----------

    def search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Iterable[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense + BM25 and fuse with Reciprocal Rank Fusion."""
        dense = self._vs.search(query, top_k=top_k, document_ids=document_ids)
        lexical = self._bm25_search(query, top_k=top_k, document_ids=document_ids)
        return self._rrf(dense, lexical, top_k=top_k)

    def _bm25_search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Iterable[str] | None,
    ) -> list[RetrievedChunk]:
        with self._lock:
            bm25 = self._bm25
            corpus = self._corpus
        if bm25 is None or not corpus:
            return []
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = bm25.get_scores(tokens)
        allowed = set(document_ids) if document_ids else None
        pairs = [
            (scores[i], corpus[i])
            for i in range(len(corpus))
            if allowed is None or corpus[i].document_id in allowed
        ]
        pairs.sort(key=lambda p: p[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                page=c.page,
                text=c.text,
                score=float(s),
            )
            for s, c in pairs[:top_k]
            if s > 0
        ]

    def _rrf(
        self,
        dense: list[RetrievedChunk],
        lexical: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Reciprocal Rank Fusion: score = sum(1 / (k + rank)) across retrievers."""
        fused: dict[str, dict] = {}
        for rank, hit in enumerate(dense, start=1):
            entry = fused.setdefault(hit.chunk_id, {"hit": hit, "score": 0.0})
            entry["score"] += 1.0 / (self._rrf_k + rank)
        for rank, hit in enumerate(lexical, start=1):
            entry = fused.setdefault(hit.chunk_id, {"hit": hit, "score": 0.0})
            entry["score"] += 1.0 / (self._rrf_k + rank)

        ordered = sorted(fused.values(), key=lambda e: e["score"], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk_id=e["hit"].chunk_id,
                document_id=e["hit"].document_id,
                filename=e["hit"].filename,
                page=e["hit"].page,
                text=e["hit"].text,
                score=e["score"],
            )
            for e in ordered
        ]
