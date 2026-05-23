# AI-Powered Document Assistant

A production-ready **RAG (Retrieval-Augmented Generation)** service. Upload PDFs,
ask grounded questions, get cited answers — with conversation memory, hybrid
search, reranking, streaming, and a swappable LLM/embedding backend that runs
free with Ollama or paid with OpenAI.

Built with FastAPI, LangGraph, ChromaDB, and a clean layered architecture
designed for real-world extension.

---

## Table of contents
- [Features](#features)
- [Architecture](#architecture)
- [Tech stack & rationale](#tech-stack--rationale)
- [Quick start](#quick-start)
- [API documentation](#api-documentation)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Design decisions & tradeoffs](#design-decisions--tradeoffs)
- [Bonus features implemented](#bonus-features-implemented)
- [Testing](#testing)
- [Future improvements](#future-improvements)

---

## Features

**Core**
- Upload one or more PDFs via a multipart endpoint
- Text extraction (PyMuPDF, pypdf fallback), cleanup, recursive chunking with overlap
- Embedding + persistent vector storage in ChromaDB
- RAG-powered question answering with **inline citations**
- Per-session **conversation memory** (last N turns)
- Async FastAPI with structured JSON logging, request IDs, exception handlers
- Dockerfile + docker-compose for local runs

**Bonus**
- **LangGraph** workflow with explicit nodes (rewrite → retrieve → rerank → generate)
- **SSE streaming** responses (`stream=true`)
- **Hybrid search**: dense (Chroma) + BM25, fused with Reciprocal Rank Fusion
- **Cross-encoder reranking** (sentence-transformers)
- **Provider abstraction**: OpenAI ↔ Ollama (LLM), OpenAI ↔ sentence-transformers (embeddings)
- **API-key authentication** (constant-time compare, optional in dev)
- **Structured logging** with request ID propagation via `ContextVar`
- **Unit tests** (pytest, async, fake providers — no network in CI)
- **GitHub Actions CI**

---

## Architecture

```
                      ┌────────────────────────────────────────────────┐
                      │              FastAPI (Uvicorn)                 │
                      │  Middleware: request-id │ logging │ API-key    │
                      └──────────┬─────────────────────────┬───────────┘
                                 │                         │
                       ┌─────────▼────────┐      ┌─────────▼──────────┐
                       │  /upload router  │      │   /chat router     │
                       │  (PDF ingest)    │      │ (sync + SSE stream)│
                       └─────────┬────────┘      └─────────┬──────────┘
                                 │                         │
                ┌────────────────▼─────────────┐  ┌────────▼──────────┐
                │     DocumentProcessor        │  │   RAGPipeline      │
                │  parse → clean → chunk       │  │ (LangGraph compiled│
                │  (PyMuPDF + RecursiveSplit)  │  │  StateGraph)       │
                └────────────────┬─────────────┘  └────────┬──────────┘
                                 │                         │
                       ┌─────────▼─────────────────────────▼─────────┐
                       │           Service abstractions              │
                       │  EmbeddingProvider │ LLMProvider │ Reranker │
                       │  VectorStore       │ MemoryStore  │ Hybrid  │
                       └─────────┬─────────────────────┬──────────────┘
                                 │                     │
                       ┌─────────▼──────┐    ┌─────────▼────────┐
                       │   ChromaDB     │    │  OpenAI │ Ollama │
                       │  (persistent)  │    │  (pluggable)     │
                       └────────────────┘    └──────────────────┘
```

### LangGraph workflow

```
        ┌────────┐    ┌─────────┐    ┌─────────┐    ┌──────────┐    ┌──────────┐
START → │ rewrite│ →  │ retrieve│ →  │ rerank  │ →  │ generate │ →  │  format  │ → END
        │  query │    │ (hybrid)│    │ (xenc.) │    │  (LLM)   │    │ citations│
        └────────┘    └─────────┘    └─────────┘    └──────────┘    └──────────┘
                            │ no hits
                            ▼
                     ┌──────────────┐
                     │ no_context   │ → END
                     │  fallback    │
                     └──────────────┘
```

### Request flow (chat)

1. Request hits `/chat`. Middleware stamps a request ID and starts timing.
2. API-key dependency runs (no-op when `AUTH_ENABLED=false`).
3. Pydantic validates the body.
4. `RAGPipeline.answer` (or `astream` if `stream=true`):
   - Runs **hybrid retrieval** (dense + BM25, fused via RRF)
   - **Reranks** top candidates with a cross-encoder
   - Builds a prompt with the cited context + recent memory
   - Calls the configured **LLM provider** (sync or streaming)
   - Appends turn to **conversation memory**
5. Response is returned with **`citations`** so the client can show sources.

---

## Tech stack & rationale

| Component | Choice | Why this one |
|---|---|---|
| API framework | **FastAPI + Uvicorn** | First-class async, native Pydantic, automatic OpenAPI docs |
| Orchestration | **LangGraph** | Inspectable StateGraph, conditional edges, ready for agentic extensions |
| LLM | **OpenAI (default) / Ollama (fallback)** behind an ABC | Default is strong out of the box, Ollama lets evaluators run free + offline |
| Embeddings | **sentence-transformers (default) / OpenAI** | Local-first means no key required to demo; OpenAI is one env flip away |
| Vector DB | **ChromaDB (persistent)** | Embedded — zero ops, docker-friendly, good metadata filtering, easy to swap for Qdrant/pgvector later |
| Hybrid search | **rank-bm25 + Chroma + RRF** | Catches exact-token queries (names, IDs, codes) that pure vector search misses |
| Reranking | **cross-encoder/ms-marco-MiniLM-L-6-v2** | Significant precision lift, fully local, ~80 MB, lazy-loaded |
| PDF parsing | **PyMuPDF primary, pypdf fallback** | PyMuPDF is the fastest and most accurate; pypdf guarantees install everywhere |
| Validation/config | **Pydantic v2 + pydantic-settings** | Type-safe single source of truth; testable via dependency override |
| Logging | **Stdlib + custom JSON formatter + ContextVar** | Greppable JSON, no extra runtime dep, request ID flows everywhere |
| Tests | **pytest + httpx TestClient + fakes** | Fast, deterministic, no network in CI; covers HTTP + pipeline + chunking |
| Auth | **API-key header, constant-time compare** | Lowest friction for evaluators; production would layer JWT on top |

---

## Quick start

### Option 1 — Docker (recommended)

**With OpenAI** (paid, fastest):
```bash
cp .env.example .env
# edit .env: set OPENAI_API_KEY=sk-...
docker compose up --build
```

**With Ollama** (free, offline):
```bash
cp .env.example .env
# edit .env:
#   LLM_PROVIDER=ollama
#   OLLAMA_BASE_URL=http://ollama:11434
#   OLLAMA_MODEL=llama3.2
docker compose --profile ollama up --build
docker compose exec ollama ollama pull llama3.2
```

The API is now at <http://localhost:8000>. Interactive docs: <http://localhost:8000/docs>.

### Option 2 — Local Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # edit as needed
uvicorn app.main:app --reload --port 8000
```

The first request that touches the reranker downloads ~80 MB of model weights;
the embedding model (~90 MB) is fetched on first embedding call. Subsequent
runs are instant.

---

## API documentation

All endpoints accept and return JSON. When `AUTH_ENABLED=true`, send the
configured key in `X-API-Key`. Interactive Swagger UI is at **`/docs`**.

### `GET /health`
Liveness/readiness. Always cheap.

```bash
curl http://localhost:8000/health
```
```json
{
  "status": "ok",
  "version": "0.1.0",
  "llm_provider": "openai",
  "embedding_provider": "sentence-transformers",
  "documents_indexed": 142
}
```

### `POST /upload`
Upload one or more PDFs. `multipart/form-data`.

```bash
curl -X POST http://localhost:8000/upload \
  -F "files=@/path/to/report.pdf" \
  -F "files=@/path/to/whitepaper.pdf"
```
```json
{
  "documents": [
    {
      "document_id": "9f2a...",
      "filename": "report.pdf",
      "pages": 14,
      "chunks": 38,
      "size_bytes": 218341,
      "uploaded_at": "2026-05-23T10:14:02Z",
      "status": "indexed"
    }
  ]
}
```

Errors: `400` empty file, `413` too large, `415` not a PDF, `422` no extractable text (scanned PDF).

### `GET /documents`
List indexed documents.

### `DELETE /documents/{document_id}`
Remove a document and all its chunks.

### `POST /chat` — sync

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
        "question": "How did Q3 revenue compare to Q2?",
        "session_id": "demo-1"
      }'
```
```json
{
  "session_id": "demo-1",
  "answer": "Q3 revenue grew 12% sequentially, driven by EMEA expansion [doc:report.pdf p.3].",
  "citations": [
    {
      "document_id": "9f2a...",
      "filename": "report.pdf",
      "page": 3,
      "chunk_id": "c12...",
      "score": 0.8714,
      "snippet": "Quarterly revenue grew 12% in Q3 driven by EMEA expansion..."
    }
  ],
  "used_documents": ["9f2a..."],
  "no_context": false
}
```

### `POST /chat` — streaming (SSE)

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"summarise the main findings","stream":true}'
```

Frames:
```
event: citations
data: {"citations":[...], "no_context": false}

event: token
data: {"text":"The"}

event: token
data: {"text":" main"}

...

event: done
data: {"answer":"...", "session_id":"...", "no_context": false}
```

You can filter retrieval to specific documents:
```json
{"question":"...", "document_ids":["9f2a..."]}
```

### `DELETE /chat/{session_id}`
Clear conversation memory for that session.

---

## Configuration

All configuration is environment-driven via `.env` (see `.env.example` for the
full annotated list). Highlights:

| Var | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `ollama` |
| `LLM_MODEL` | `gpt-4o-mini` | model id for the chosen provider |
| `EMBEDDING_PROVIDER` | `sentence-transformers` | `openai` or `sentence-transformers` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | swap for `text-embedding-3-small` with OpenAI |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | mount this as a volume in Docker |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `100` | characters |
| `RETRIEVAL_TOP_K` | `8` | candidates before rerank |
| `RERANK_TOP_K` | `4` | passed to LLM |
| `RERANK_ENABLED` | `true` | turn off for low-latency demos |
| `HYBRID_SEARCH_ENABLED` | `true` | falls back to pure dense if false |
| `MEMORY_MAX_TURNS` | `6` | conversation memory window |
| `MAX_UPLOAD_SIZE_MB` | `25` | per-file upload limit |
| `AUTH_ENABLED` | `false` | flip on, then set `API_KEYS=...` |
| `API_KEYS` | "" | comma-separated, sent as `X-API-Key` |

API keys are **never** logged or echoed.

---

## Project layout

```
app/
├── api/                  # FastAPI routers — thin HTTP layer
│   ├── deps.py           # DI providers, no business logic
│   ├── health.py
│   ├── upload.py
│   └── chat.py
├── core/                 # Cross-cutting concerns
│   ├── config.py         # pydantic-settings, validated at startup
│   ├── logging.py        # JSON formatter, request-id propagation
│   ├── security.py       # API-key dependency
│   ├── exceptions.py     # AppError + handlers
│   └── request_context.py
├── graph/                # LangGraph workflow
│   ├── state.py
│   └── workflow.py
├── models/               # Pydantic request/response schemas
│   ├── chat.py
│   ├── document.py
│   └── common.py
├── services/             # Domain logic — no FastAPI imports here
│   ├── document_processor.py
│   ├── embeddings.py     # provider ABC + OpenAI + sentence-transformers
│   ├── llm.py            # provider ABC + OpenAI + Ollama (raw httpx)
│   ├── vector_store.py   # ChromaDB wrapper
│   ├── hybrid_search.py  # BM25 + dense fusion (RRF)
│   ├── reranker.py       # cross-encoder
│   ├── memory.py         # per-session ring buffer
│   └── rag_pipeline.py   # orchestrates the whole thing
└── main.py               # app factory, lifespan, middleware
tests/
.github/workflows/ci.yml
Dockerfile
docker-compose.yml
requirements.txt
.env.example
```

---

## Design decisions & tradeoffs

**Provider abstraction over picking "best" library.** I want the codebase to
survive its first vendor change. `LLMProvider` / `EmbeddingProvider` are
deliberately narrow ABCs — they only expose what the rest of the system needs.
Tradeoff: lowest-common-denominator interface, no provider-specific knobs in
the core path.

**Why ChromaDB, not Qdrant / pgvector / Pinecone?** For a self-contained
project that needs to run on a laptop and in CI, an embedded store with a
persistent directory is the lowest-friction option. Wrapping it behind
`VectorStore` means swapping to Qdrant is one class away.

**Hybrid retrieval is on by default.** Pure dense retrieval struggles with
named entities, IDs, codes, and rare terms. Reciprocal Rank Fusion is
parameter-light (one `k`) and robust to score-scale mismatches between BM25
and cosine similarity — better default than weighted score fusion.

**Reranking is a precision/latency lever.** A cross-encoder is meaningfully
better than bi-encoder similarity for the final ranking step. The model is
~80MB and loads lazily, so first call pays a one-time cost. Toggleable for
demos that need to be snappy.

**LangGraph alongside a programmatic pipeline.** Both exist on purpose. The
API talks to `RAGPipeline` because it has clean `answer`/`astream` ergonomics
and supports SSE without leaking graph internals. The compiled StateGraph is
the extension point for true agentic behavior (tool use, conditional
re-retrieval, multi-hop). Today they share helpers and prompts.

**Memory is in-process, bounded, per-session.** Simplest thing that works for
the assignment. The interface is small enough that a Redis-backed
implementation slots in trivially — documented in *Future improvements*.

**Streaming uses raw `StreamingResponse` over an SSE helper.** Frames are
JSON-encoded events with explicit `event:` names. Works in browsers, `curl
-N`, and any HTTP client. SSE was chosen over WebSockets because the channel
is one-way and the SSE story in browsers is dead-simple.

**Security is opt-in, not opt-out.** Auth defaults to *off* so an evaluator
can run the app with one `docker compose up`. The API-key flow is constant-
time, env-driven, and never logged. Real deployments flip `AUTH_ENABLED=true`
and set `API_KEYS=...`.

**Error contract is stable.** All domain errors map to a fixed JSON shape:
`{error: {code, message, request_id, detail?}}`. Tracebacks never leak. Codes
are stable strings so clients can branch on them.

**Tests use real Chroma and fake LLMs.** Real Chroma exercises the actual
query path; fakes for LLM/embeddings keep tests offline, deterministic, and
fast. That's the right boundary for unit-ish tests; provider integration
tests would live in a separate suite gated on secrets.

**Tradeoffs I'm aware of:**
- BM25 is in-memory, rebuilt at upload — fine up to ~1M chunks; past that we'd switch to OpenSearch.
- Conversation memory is process-local — fine for a single replica.
- We don't OCR scanned PDFs — flagged as a future improvement.
- We send the full chunk text in the prompt with no token budgeting — for production we'd add a budget-aware packer.

---

## Bonus features implemented

| Bonus | Status | Where |
|---|---|---|
| LangGraph orchestration | ✅ | `app/graph/workflow.py` |
| Streaming responses (SSE) | ✅ | `app/api/chat.py` + `RAGPipeline.astream` |
| Reranking | ✅ | `app/services/reranker.py` (cross-encoder) |
| Hybrid search (semantic + BM25) | ✅ | `app/services/hybrid_search.py` (RRF) |
| Structured logging / request IDs | ✅ | `app/core/logging.py`, `request_context.py` |
| Unit tests (pytest) | ✅ | `tests/` (chunking, store, pipeline, API) |
| API-key authentication | ✅ | `app/core/security.py` |
| CI/CD (GitHub Actions) | ✅ | `.github/workflows/ci.yml` |

---

## Testing

```bash
pip install -r requirements.txt
pytest -q
```

The test suite uses fake providers — **no API keys or network access required**.

---

## Future improvements

- **OCR fallback for scanned PDFs** (Tesseract or AWS Textract; behind a feature flag)
- **Multi-tenant isolation**: per-user namespaces in Chroma + per-key quotas
- **Persistent conversation memory**: Redis backend with TTL
- **Streaming citations**: emit citations *as they're chosen* during agentic re-retrieval
- **Evaluation harness**: golden Q/A pairs, hit-rate + faithfulness scoring (Ragas)
- **Observability**: OpenTelemetry traces, Prometheus metrics, token-cost ledger
- **Scale-out vector store**: swap Chroma for Qdrant or pgvector (the wrapper is ready)
- **Document-aware chunking**: layout-aware splitter (unstructured.io) for tables/figures
- **PII redaction** on ingest + audit log of who-asked-what-when
- **Caching layer**: hash(question, doc_ids) → answer for hot questions
