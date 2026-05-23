"""ChromaDB-backed vector store.

The rest of the system treats this as an opaque KV+ANN store keyed by
`chunk_id`. Each chunk carries a metadata dict with `document_id`, `filename`,
`page`, and the text in `documents` so we can return citations cheaply.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

from app.core.config import Settings
from app.core.exceptions import VectorStoreError
from app.services.document_processor import Chunk
from app.services.embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """A scored hit returned from the vector store."""

    chunk_id: str
    document_id: str
    filename: str
    page: int
    text: str
    score: float  # Higher = more similar (we invert Chroma's distance)


class VectorStore:
    """Thin wrapper around a persistent Chroma collection."""

    def __init__(self, settings: Settings, embeddings: EmbeddingProvider):
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except Exception as e:
            raise VectorStoreError(f"Failed to import chromadb: {e}") from e

        self._embeddings = embeddings
        try:
            self._client = chromadb.PersistentClient(
                path=settings.chroma_persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            # We supply embeddings ourselves (provider-abstracted), so use cosine
            # distance and pass embedding_function=None.
            self._collection = self._client.get_or_create_collection(
                name=settings.chroma_collection,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
        except Exception as e:
            raise VectorStoreError(f"Failed to open Chroma collection: {e}") from e

    # ---------- writes ----------

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and persist a batch of chunks."""
        if not chunks:
            return
        try:
            embeddings = self._embeddings.embed_documents([c.text for c in chunks])
            self._collection.add(
                ids=[c.chunk_id for c in chunks],
                embeddings=embeddings,
                documents=[c.text for c in chunks],
                metadatas=[
                    {
                        "document_id": c.document_id,
                        "filename": c.filename,
                        "page": c.page,
                    }
                    for c in chunks
                ],
            )
        except Exception as e:
            raise VectorStoreError(f"Vector store add failed: {e}") from e

    def delete_document(self, document_id: str) -> None:
        try:
            self._collection.delete(where={"document_id": document_id})
        except Exception as e:
            raise VectorStoreError(f"Vector store delete failed: {e}") from e

    # ---------- reads ----------

    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception as e:
            raise VectorStoreError(f"Vector store count failed: {e}") from e

    def search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Iterable[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Semantic search; optionally restricted to specific documents."""
        if top_k <= 0:
            return []
        if self.count() == 0:
            return []

        try:
            query_emb = self._embeddings.embed_query(query)
            where = self._build_where(document_ids)
            kwargs = {
                "query_embeddings": [query_emb],
                "n_results": top_k,
                "include": ["documents", "metadatas", "distances"],
            }
            if where is not None:
                kwargs["where"] = where
            res = self._collection.query(**kwargs)
        except Exception as e:
            raise VectorStoreError(f"Vector store query failed: {e}") from e

        return self._normalise(res)

    def all_chunks(self) -> list[RetrievedChunk]:
        """Return every chunk in the collection (for BM25 index rebuild)."""
        try:
            res = self._collection.get(include=["documents", "metadatas"])
        except Exception as e:
            raise VectorStoreError(f"Vector store scan failed: {e}") from e

        out: list[RetrievedChunk] = []
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        for cid, text, meta in zip(ids, docs, metas):
            meta = meta or {}
            out.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_id=meta.get("document_id", ""),
                    filename=meta.get("filename", ""),
                    page=int(meta.get("page", 0) or 0),
                    text=text or "",
                    score=0.0,
                )
            )
        return out

    def list_documents(self) -> list[dict]:
        """Aggregate distinct documents present in the collection."""
        try:
            res = self._collection.get(include=["metadatas"])
        except Exception as e:
            raise VectorStoreError(f"Vector store scan failed: {e}") from e

        agg: dict[str, dict] = {}
        for meta in res.get("metadatas") or []:
            if not meta:
                continue
            doc_id = meta.get("document_id")
            if not doc_id:
                continue
            entry = agg.setdefault(
                doc_id,
                {
                    "document_id": doc_id,
                    "filename": meta.get("filename", ""),
                    "pages": 0,
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
            entry["pages"] = max(entry["pages"], int(meta.get("page", 0) or 0))
        return list(agg.values())

    # ---------- helpers ----------

    @staticmethod
    def _build_where(document_ids: Iterable[str] | None) -> dict | None:
        if not document_ids:
            return None
        ids = [d for d in document_ids if d]
        if not ids:
            return None
        if len(ids) == 1:
            return {"document_id": ids[0]}
        return {"document_id": {"$in": ids}}

    @staticmethod
    def _normalise(res: dict) -> list[RetrievedChunk]:
        # Chroma returns 2D lists keyed by query. We always submit one query.
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        hits: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            # Cosine distance -> similarity in [0, 1]-ish (clamped).
            score = max(0.0, 1.0 - float(dist))
            hits.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_id=meta.get("document_id", ""),
                    filename=meta.get("filename", ""),
                    page=int(meta.get("page", 0) or 0),
                    text=text or "",
                    score=score,
                )
            )
        return hits
