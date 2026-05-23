"""RAG pipeline — orchestrates retrieval, reranking, prompt building, generation.

This module exposes the high-level `answer()` and `astream()` operations the
API layer calls. Internally it delegates the graph dance to LangGraph
(`app.graph.workflow`) but keeps the prompt templates and helpers here so the
graph nodes stay small.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import AsyncIterator

from app.core.config import Settings
from app.models.chat import Citation
from app.services.hybrid_search import HybridSearcher
from app.services.llm import LLMProvider
from app.services.memory import ConversationMemory
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a precise, grounded document assistant.

Rules:
1. Answer ONLY from the provided context. Never use outside knowledge.
2. If the context does not contain the answer, say so explicitly.
3. Cite sources inline as [doc:FILENAME p.PAGE] whenever you make a claim.
4. Keep answers concise, factual, and structured (bullets when helpful).
5. If the user's question is ambiguous, ask for clarification rather than guess.
"""

NO_CONTEXT_REPLY = (
    "I couldn't find anything relevant in the uploaded documents to answer that. "
    "Try rephrasing the question, or upload a document that covers this topic."
)


@dataclass
class PipelineResult:
    """Output of a non-streaming pipeline run."""

    answer: str
    citations: list[Citation]
    used_documents: list[str]
    no_context: bool


class RAGPipeline:
    """High-level RAG orchestration. The API layer talks only to this class."""

    def __init__(
        self,
        *,
        settings: Settings,
        vector_store: VectorStore,
        hybrid: HybridSearcher,
        reranker: CrossEncoderReranker,
        llm: LLMProvider,
        memory: ConversationMemory,
    ):
        self._settings = settings
        self._vs = vector_store
        self._hybrid = hybrid
        self._reranker = reranker
        self._llm = llm
        self._memory = memory

    # ---------- public ----------

    async def answer(
        self,
        *,
        question: str,
        session_id: str,
        document_ids: list[str] | None = None,
    ) -> PipelineResult:
        chunks = self._retrieve(question, document_ids)
        if not chunks:
            self._memory.append(session_id, "user", question)
            self._memory.append(session_id, "assistant", NO_CONTEXT_REPLY)
            return PipelineResult(
                answer=NO_CONTEXT_REPLY,
                citations=[],
                used_documents=[],
                no_context=True,
            )

        system, user = self._build_prompt(question, session_id, chunks)
        answer_text = await self._llm.generate(system=system, user=user)
        answer_text = (answer_text or "").strip()

        self._memory.append(session_id, "user", question)
        self._memory.append(session_id, "assistant", answer_text)

        return PipelineResult(
            answer=answer_text,
            citations=self._citations(chunks),
            used_documents=sorted({c.document_id for c in chunks if c.document_id}),
            no_context=False,
        )

    async def astream(
        self,
        *,
        question: str,
        session_id: str,
        document_ids: list[str] | None = None,
    ) -> AsyncIterator[dict]:
        """Yield SSE-ready event dicts: {event, data}.

        Events:
        - "citations" — emitted first (so clients can render sources eagerly)
        - "token"     — repeated, one per LLM token chunk
        - "done"      — final marker carrying the full answer
        """
        chunks = self._retrieve(question, document_ids)
        if not chunks:
            self._memory.append(session_id, "user", question)
            self._memory.append(session_id, "assistant", NO_CONTEXT_REPLY)
            yield {"event": "citations", "data": {"citations": [], "no_context": True}}
            yield {"event": "token", "data": {"text": NO_CONTEXT_REPLY}}
            yield {
                "event": "done",
                "data": {
                    "answer": NO_CONTEXT_REPLY,
                    "session_id": session_id,
                    "no_context": True,
                },
            }
            return

        citations = self._citations(chunks)
        yield {
            "event": "citations",
            "data": {
                "citations": [c.model_dump() for c in citations],
                "no_context": False,
            },
        }

        system, user = self._build_prompt(question, session_id, chunks)
        collected: list[str] = []
        async for piece in self._llm.astream(system=system, user=user):
            collected.append(piece)
            yield {"event": "token", "data": {"text": piece}}

        full = "".join(collected).strip()
        self._memory.append(session_id, "user", question)
        self._memory.append(session_id, "assistant", full)

        yield {
            "event": "done",
            "data": {
                "answer": full,
                "session_id": session_id,
                "no_context": False,
            },
        }

    # ---------- internals ----------

    def _retrieve(
        self, question: str, document_ids: list[str] | None
    ) -> list[RetrievedChunk]:
        """Retrieve → rerank pipeline. Returns the final top-k chunks."""
        s = self._settings
        if s.hybrid_search_enabled:
            candidates = self._hybrid.search(
                question, top_k=s.retrieval_top_k, document_ids=document_ids
            )
        else:
            candidates = self._vs.search(
                question, top_k=s.retrieval_top_k, document_ids=document_ids
            )

        if not candidates:
            return []

        if s.rerank_enabled and len(candidates) > 1:
            return self._reranker.rerank(
                question, candidates, top_k=s.rerank_top_k
            )
        return candidates[: s.rerank_top_k]

    def _build_prompt(
        self,
        question: str,
        session_id: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[str, str]:
        history = self._memory.as_prompt(session_id)
        context = "\n\n".join(
            f"[{i+1}] (doc:{c.filename} p.{c.page})\n{c.text}"
            for i, c in enumerate(chunks)
        )
        user_msg = (
            (f"Conversation so far:\n{history}\n\n" if history else "")
            + f"Context:\n{context}\n\n"
            + f"Question: {question}\n\n"
            + "Answer using only the context above. Cite sources inline as "
            + "[doc:FILENAME p.PAGE]."
        )
        return SYSTEM_PROMPT, user_msg

    @staticmethod
    def _citations(chunks: list[RetrievedChunk]) -> list[Citation]:
        out: list[Citation] = []
        for c in chunks:
            snippet = c.text.strip().replace("\n", " ")
            if len(snippet) > 240:
                snippet = snippet[:237].rstrip() + "..."
            out.append(
                Citation(
                    document_id=c.document_id,
                    filename=c.filename,
                    page=c.page or None,
                    chunk_id=c.chunk_id,
                    score=round(float(c.score), 4),
                    snippet=snippet,
                )
            )
        return out
