"""Per-request context (request id) propagated via ContextVar.

Lets every layer log/return the same request id without threading it through
every function signature.
"""

from __future__ import annotations

import uuid
from contextvars import ContextVar

_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def set_request_id(request_id: str | None = None) -> str:
    """Set (or generate) and return the current request id."""
    rid = request_id or uuid.uuid4().hex
    _request_id_ctx.set(rid)
    return rid


def get_request_id() -> str:
    """Return the current request id, or '-' if unset."""
    return _request_id_ctx.get()
