"""FastAPI dependency providers.

Every long-lived component (embeddings model, vector store, reranker, LLM,
hybrid index, memory, RAG pipeline) is built once at startup and retrieved
here via tiny dependency functions. This keeps routes clean and lets tests
override any piece with `app.dependency_overrides`.
"""

from __future__ import annotations

from fastapi import Request

from app.services.document_processor import DocumentProcessor
from app.services.hybrid_search import HybridSearcher
from app.services.llm import LLMProvider
from app.services.memory import ConversationMemory
from app.services.rag_pipeline import RAGPipeline
from app.services.reranker import CrossEncoderReranker
from app.services.vector_store import VectorStore


def get_document_processor(request: Request) -> DocumentProcessor:
    return request.app.state.document_processor


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_hybrid(request: Request) -> HybridSearcher:
    return request.app.state.hybrid


def get_reranker(request: Request) -> CrossEncoderReranker:
    return request.app.state.reranker


def get_llm(request: Request) -> LLMProvider:
    return request.app.state.llm


def get_memory(request: Request) -> ConversationMemory:
    return request.app.state.memory


def get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline
