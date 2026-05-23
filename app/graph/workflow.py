"""LangGraph workflow definition.

This wraps the same retrieve → rerank → generate flow that `RAGPipeline`
exposes as a programmatic API, but expressed as an inspectable StateGraph.

Why two front-ends?
- `RAGPipeline.answer/astream` is what the API layer uses (simpler, supports SSE).
- The graph form is what we'd extend for genuinely agentic flows: tool-using
  steps, conditional re-retrieval, multi-hop reasoning. It's wired up here so
  the architecture is ready for that without changing the API contract.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from app.core.config import Settings
from app.graph.state import RAGState
from app.services.hybrid_search import HybridSearcher
from app.services.llm import LLMProvider
from app.services.memory import ConversationMemory
from app.services.rag_pipeline import NO_CONTEXT_REPLY, SYSTEM_PROMPT
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import VectorStore


def build_workflow(
    *,
    settings: Settings,
    vector_store: VectorStore,
    hybrid: HybridSearcher,
    reranker: CrossEncoderReranker,
    llm: LLMProvider,
    memory: ConversationMemory,
):
    """Compile and return the RAG StateGraph."""

    # ---- Nodes ----

    def rewrite_query(state: RAGState) -> RAGState:
        """Light-touch query normalisation.

        Real systems would call an LLM here to expand abbreviations or generate
        sub-queries. We keep it deterministic for tests + cost — easy to swap.
        """
        q = (state.get("question") or "").strip()
        return {"rewritten_query": q}

    def retrieve(state: RAGState) -> RAGState:
        q = state.get("rewritten_query") or state.get("question") or ""
        doc_ids = state.get("document_ids")
        if settings.hybrid_search_enabled:
            hits = hybrid.search(q, top_k=settings.retrieval_top_k, document_ids=doc_ids)
        else:
            hits = vector_store.search(q, top_k=settings.retrieval_top_k, document_ids=doc_ids)
        return {"retrieved": hits, "no_context": not hits}

    def rerank(state: RAGState) -> RAGState:
        hits = state.get("retrieved") or []
        if not hits:
            return {"reranked": []}
        if not settings.rerank_enabled or len(hits) <= 1:
            return {"reranked": hits[: settings.rerank_top_k]}
        top = reranker.rerank(
            state.get("rewritten_query") or state.get("question") or "",
            hits,
            top_k=settings.rerank_top_k,
        )
        return {"reranked": top}

    async def generate(state: RAGState) -> RAGState:
        chunks = state.get("reranked") or []
        question = state.get("question") or ""
        session_id = state.get("session_id") or ""

        history = memory.as_prompt(session_id)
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
        answer = await llm.generate(system=SYSTEM_PROMPT, user=user_msg)
        return {"answer": (answer or "").strip()}

    def no_context_node(_: RAGState) -> RAGState:
        return {"answer": NO_CONTEXT_REPLY}

    # ---- Wiring ----

    g = StateGraph(RAGState)
    g.add_node("rewrite", rewrite_query)
    g.add_node("retrieve", retrieve)
    g.add_node("rerank", rerank)
    g.add_node("generate", generate)
    g.add_node("no_context", no_context_node)

    g.set_entry_point("rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_conditional_edges(
        "retrieve",
        lambda s: "no_context" if s.get("no_context") else "rerank",
        {"no_context": "no_context", "rerank": "rerank"},
    )
    g.add_edge("rerank", "generate")
    g.add_edge("generate", END)
    g.add_edge("no_context", END)

    return g.compile()
