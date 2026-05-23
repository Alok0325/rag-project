"""LLM provider abstraction.

Defines a thin `LLMProvider` interface with sync (`generate`) and streaming
(`astream`) methods so the rest of the system never imports a specific SDK.

Implementations:
- OpenAILLM   — paid, fast, default
- OllamaLLM   — local & free; lets evaluators run the whole stack offline
"""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator, Protocol, runtime_checkable

import httpx

from app.core.config import Settings
from app.core.exceptions import LLMProviderError

logger = logging.getLogger(__name__)


@runtime_checkable
class LLMProvider(Protocol):
    """Async LLM contract."""

    async def generate(self, *, system: str, user: str) -> str: ...

    async def astream(self, *, system: str, user: str) -> AsyncIterator[str]: ...


# ---------- OpenAI ----------

class OpenAILLM:
    """OpenAI-compatible chat completion provider."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        if not api_key:
            raise LLMProviderError("OPENAI_API_KEY is required for the OpenAI LLM.")
        try:
            from langchain_openai import ChatOpenAI
            kwargs = {
                "model": model,
                "api_key": api_key,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if base_url:
                kwargs["base_url"] = base_url
            self._llm = ChatOpenAI(**kwargs)
        except Exception as e:
            raise LLMProviderError(f"Failed to init OpenAI LLM: {e}") from e

    async def generate(self, *, system: str, user: str) -> str:
        try:
            resp = await self._llm.ainvoke(
                [{"role": "system", "content": system}, {"role": "user", "content": user}]
            )
            return resp.content if hasattr(resp, "content") else str(resp)
        except Exception as e:
            raise LLMProviderError(f"OpenAI generate failed: {e}") from e

    async def astream(self, *, system: str, user: str) -> AsyncIterator[str]:
        try:
            async for chunk in self._llm.astream(
                [{"role": "system", "content": system}, {"role": "user", "content": user}]
            ):
                text = getattr(chunk, "content", None)
                if text:
                    yield text
        except Exception as e:
            raise LLMProviderError(f"OpenAI stream failed: {e}") from e


# ---------- Ollama ----------

class OllamaLLM:
    """Local Ollama provider. Used when LLM_PROVIDER=ollama.

    Talks directly to the Ollama REST API to avoid pulling in another SDK.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout: float = 120.0,
    ):
        self._model = model
        self._base = base_url.rstrip("/")
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout

    def _payload(self, system: str, user: str, stream: bool) -> dict:
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": stream,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }

    async def generate(self, *, system: str, user: str) -> str:
        url = f"{self._base}/api/chat"
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                r = await client.post(url, json=self._payload(system, user, stream=False))
                r.raise_for_status()
                body = r.json()
                return body.get("message", {}).get("content", "")
        except Exception as e:
            raise LLMProviderError(f"Ollama generate failed: {e}") from e

    async def astream(self, *, system: str, user: str) -> AsyncIterator[str]:
        url = f"{self._base}/api/chat"
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream(
                    "POST", url, json=self._payload(system, user, stream=True)
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        piece = obj.get("message", {}).get("content")
                        if piece:
                            yield piece
                        if obj.get("done"):
                            break
        except Exception as e:
            raise LLMProviderError(f"Ollama stream failed: {e}") from e


# ---------- Factory ----------

def build_llm_provider(settings: Settings) -> LLMProvider:
    """Construct the configured LLM provider."""
    provider = settings.llm_provider.lower()
    logger.info(
        "llm_provider_init",
        extra={"provider": provider, "model": settings.llm_model},
    )
    if provider == "openai":
        return OpenAILLM(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url or None,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if provider == "ollama":
        return OllamaLLM(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    raise LLMProviderError(f"Unknown LLM provider: {provider}")
