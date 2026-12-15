"""LLM provider abstraction with Ollama (local default) and OpenAI implementations.

Design notes:
    - An abstract `LLMClient` base class decouples business logic from any
      specific vendor SDK or transport.
    - Retries with exponential backoff are applied ONLY to transient errors
      (timeouts, network errors, HTTP 429/5xx), while configuration/auth errors
      (missing API key, HTTP 401/400) fail immediately.
"""

from abc import ABC, abstractmethod
import logging
import time
from typing import Callable, TypeVar

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
)

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


class LLMError(Exception):
    """Base exception for all LLM client failures."""


class LLMConfigurationError(LLMError):
    """Raised when required provider configuration (e.g., API key) is invalid."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds the configured timeout."""


class LLMProviderError(LLMError):
    """Raised when the upstream LLM provider is unreachable or returns an error."""


class _RetryableError(Exception):
    """Internal marker wrapping transient errors eligible for backoff retries."""

    def __init__(self, wrapped: LLMError) -> None:
        super().__init__(str(wrapped))
        self.wrapped = wrapped


class LLMClient(ABC):
    """Abstract interface implemented by all LLM providers."""

    provider_name: str = "base"

    def __init__(
        self,
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.backoff_seconds = max(0.0, backoff_seconds)

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given system instructions and a user prompt."""

    def check_health(self) -> tuple[bool, str]:
        """Return `(is_reachable, status_detail)` for health probes."""
        return True, f"{self.provider_name} configured"

    def _run_with_retry(self, operation: Callable[[], _T]) -> _T:
        """Execute `operation`, retrying transient failures with exponential backoff."""
        last_error: LLMError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return operation()
            except _RetryableError as exc:
                last_error = exc.wrapped
                if attempt >= self.max_retries:
                    break
                delay = self.backoff_seconds * (2**attempt)
                logger.warning(
                    "%s request failed (%s); retrying in %.2fs (attempt %d/%d)",
                    self.provider_name,
                    last_error,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                if delay > 0:
                    time.sleep(delay)

        assert last_error is not None
        raise last_error


class OllamaClient(LLMClient):
    """HTTP client for a local Ollama server (`/api/chat`)."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
        )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._http_client = http_client

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send a non-streaming chat request to Ollama."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        }

        def _call() -> str:
            try:
                if self._http_client is not None:
                    response = self._http_client.post(
                        url, json=payload, timeout=self.timeout_seconds
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        response = client.post(url, json=payload)
                response.raise_for_status()
            except httpx.TimeoutException as exc:
                raise _RetryableError(
                    LLMTimeoutError(f"Ollama timed out after {self.timeout_seconds}s")
                ) from exc
            except httpx.ConnectError as exc:
                raise _RetryableError(
                    LLMProviderError(f"Could not connect to Ollama at {self.base_url}: {exc}")
                ) from exc
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                err = LLMProviderError(
                    f"Ollama returned HTTP {status}: {exc.response.text}"
                )
                if status == 429 or status >= 500:
                    raise _RetryableError(err) from exc
                raise err from exc
            except httpx.HTTPError as exc:
                raise _RetryableError(LLMProviderError(f"Ollama HTTP error: {exc}")) from exc

            try:
                data = response.json()
                content = data["message"]["content"]
            except (ValueError, KeyError, TypeError) as exc:
                raise LLMProviderError(
                    f"Unexpected response format from Ollama: {exc}"
                ) from exc

            if not isinstance(content, str) or not content.strip():
                raise LLMProviderError("Ollama returned an empty response.")
            return content.strip()

        return self._run_with_retry(_call)

    def check_health(self) -> tuple[bool, str]:
        """Ping Ollama `/api/tags` with a short timeout to verify reachability."""
        url = f"{self.base_url}/api/tags"
        try:
            if self._http_client is not None:
                resp = self._http_client.get(url, timeout=2.0)
            else:
                with httpx.Client(timeout=2.0) as client:
                    resp = client.get(url)
            resp.raise_for_status()
            return True, f"Ollama reachable at {self.base_url} (model={self.model})"
        except httpx.HTTPError as exc:
            return False, f"Ollama unreachable at {self.base_url}: {exc}"


class OpenAIClient(LLMClient):
    """Client wrapping the official OpenAI Chat Completions API."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None,
        model: str = "gpt-4o-mini",
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        sdk_client: OpenAI | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMConfigurationError(
                "OPENAI_API_KEY must be set when LLM_PROVIDER=openai."
            )
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
        )
        self.model = model
        # Disable SDK's built-in retries so our unified retry-with-backoff controls behavior.
        self._client = sdk_client or OpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request to OpenAI."""

        def _call() -> str:
            try:
                completion = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.2,
                )
            except APITimeoutError as exc:
                raise _RetryableError(
                    LLMTimeoutError(f"OpenAI timed out after {self.timeout_seconds}s")
                ) from exc
            except APIConnectionError as exc:
                raise _RetryableError(
                    LLMProviderError(f"OpenAI connection error: {exc}")
                ) from exc
            except AuthenticationError as exc:
                raise LLMConfigurationError(f"OpenAI authentication failed: {exc}") from exc
            except APIStatusError as exc:
                err = LLMProviderError(f"OpenAI API error (HTTP {exc.status_code}): {exc}")
                if exc.status_code == 429 or exc.status_code >= 500:
                    raise _RetryableError(err) from exc
                raise err from exc

            content = completion.choices[0].message.content if completion.choices else None
            if not content or not content.strip():
                raise LLMProviderError("OpenAI returned an empty response.")
            return content.strip()

        return self._run_with_retry(_call)

    def check_health(self) -> tuple[bool, str]:
        """Verify OpenAI client configuration and lightweight API reachability."""
        try:
            self._client.models.list(timeout=3.0)
            return True, f"OpenAI API reachable (model={self.model})"
        except Exception as exc:
            return False, f"OpenAI check failed: {exc}"


def create_llm_client(settings: Settings | None = None) -> LLMClient:
    """Instantiate the configured LLM client based on `LLM_PROVIDER`."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "ollama":
        return OllamaClient(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_model,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    if cfg.llm_provider == "openai":
        return OpenAIClient(
            api_key=cfg.openai_api_key,
            model=cfg.openai_model,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    raise LLMConfigurationError(f"Unsupported LLM provider: {cfg.llm_provider}")
