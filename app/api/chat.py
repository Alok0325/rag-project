"""Chat endpoint — sync answer and SSE streaming."""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator

from fastapi import APIRouter, Depends, Response
from fastapi.responses import StreamingResponse

from app.api.deps import get_memory, get_pipeline
from app.core.exceptions import ValidationError
from app.core.security import require_api_key
from app.models.chat import ChatRequest, ChatResponse
from app.services.memory import ConversationMemory
from app.services.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"], dependencies=[Depends(require_api_key)])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question about the uploaded documents",
)
async def chat(
    payload: ChatRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
    memory: ConversationMemory = Depends(get_memory),
) -> ChatResponse | StreamingResponse:
    """RAG-powered Q&A. Set `stream=true` to receive a Server-Sent Events stream."""

    question = (payload.question or "").strip()
    if not question:
        raise ValidationError("`question` must not be empty.")

    session_id = payload.session_id or memory.new_session()

    if payload.stream:
        return StreamingResponse(
            _sse_iter(pipeline, question, session_id, payload.document_ids),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # disable buffering on Nginx
            },
        )

    result = await pipeline.answer(
        question=question,
        session_id=session_id,
        document_ids=payload.document_ids,
    )
    return ChatResponse(
        session_id=session_id,
        answer=result.answer,
        citations=result.citations,
        used_documents=result.used_documents,
        no_context=result.no_context,
    )


@router.delete(
    "/chat/{session_id}",
    status_code=204,
    response_class=Response,
    summary="Reset the memory for a chat session",
)
async def reset_session(
    session_id: str,
    memory: ConversationMemory = Depends(get_memory),
):
    memory.clear(session_id)
    return Response(status_code=204)


# ---------- SSE encoding ----------

async def _sse_iter(
    pipeline: RAGPipeline,
    question: str,
    session_id: str,
    document_ids: list[str] | None,
) -> AsyncIterator[bytes]:
    """Encode pipeline events as Server-Sent Events frames."""
    try:
        async for event in pipeline.astream(
            question=question,
            session_id=session_id,
            document_ids=document_ids,
        ):
            yield _frame(event["event"], event["data"])
    except Exception as e:
        logger.exception("chat_stream_failed")
        yield _frame("error", {"message": "Stream failed.", "detail": str(e)})


def _frame(event: str, data: dict) -> bytes:
    """Serialise one SSE frame. Multi-line data is encoded as separate data lines."""
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")
