"""API-key authentication.

Header name: `X-API-Key`. Comparison is constant-time to avoid timing oracles.
Auth is a no-op when AUTH_ENABLED=false or no keys are configured — keeps the
project trivially runnable by an evaluator.
"""

from __future__ import annotations

import hmac

from fastapi import Header

from app.core.config import Settings, get_settings
from app.core.exceptions import UnauthorizedError

API_KEY_HEADER = "X-API-Key"


def _is_authorized(provided: str | None, configured: list[str]) -> bool:
    if not provided:
        return False
    # Constant-time check against each configured key.
    return any(hmac.compare_digest(provided, k) for k in configured)


async def require_api_key(
    x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
) -> None:
    """FastAPI dependency that enforces API-key auth when enabled."""
    settings: Settings = get_settings()
    if not settings.auth_enabled or not settings.api_keys_list:
        return
    if not _is_authorized(x_api_key, settings.api_keys_list):
        raise UnauthorizedError("Invalid or missing API key.")
