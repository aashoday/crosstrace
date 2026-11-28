"""LLM providers and the retry loop for the AutoAnnotator."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from typing import Protocol

import httpx
from pydantic import ValidationError

from crosstrace.autoannotate.schema import Verdict


class ProviderError(Exception):
    """Base class for provider errors."""


class TransientProviderError(ProviderError):
    """A retry can help: rate limit, server error, timeout."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class PermanentProviderError(ProviderError):
    """A retry cannot help: server not running, model missing, bad request."""


class Provider(Protocol):
    """Sends one prompt to a model. Returns the raw text of the answer."""

    name: str

    def complete(self, system: str, user: str) -> str: ...


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_verdict(text: str) -> Verdict | None:
    """Parse and validate the model text. Return None if it is not valid."""
    cleaned = _FENCE.sub("", text.strip())
    try:
        return Verdict.model_validate_json(cleaned)
    except ValidationError:
        return None


def classify(
    provider: Provider,
    system: str,
    user: str,
    max_attempts: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Verdict | None:
    """Get a valid Verdict. Return None after all attempts fail.

    A permanent error is not caught. It stops the run.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    for attempt in range(max_attempts):
        delay = 0.0
        try:
            text = provider.complete(system, user)
        except TransientProviderError as error:
            wanted = error.retry_after
            if wanted is None:
                wanted = base_delay * 2**attempt
            delay = min(wanted, max_delay)
        else:
            verdict = parse_verdict(text)
            if verdict is not None:
                return verdict
        if attempt < max_attempts - 1 and delay > 0:
            sleep(delay)
    return None


class OllamaProvider:
    """A local model served by Ollama. It needs no API key."""

    def __init__(
        self,
        model: str,
        host: str | None = None,
        seed: int = 42,
        num_ctx: int = 8192,
        timeout: float = 300.0,
        client: httpx.Client | None = None,
    ) -> None:
        address = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        if not address.startswith(("http://", "https://")):
            address = f"http://{address}"
        self.name = f"ollama:{model}"
        self._model = model
        self._url = address.rstrip("/") + "/api/chat"
        self._seed = seed
        self._num_ctx = num_ctx
        self._client = client or httpx.Client(timeout=timeout)

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": Verdict.model_json_schema(),
            "options": {
                "temperature": 0,
                "seed": self._seed,
                "num_ctx": self._num_ctx,
            },
        }
        try:
            response = self._client.post(self._url, json=payload)
        except httpx.ConnectError as error:
            raise PermanentProviderError(
                f"Cannot reach Ollama at {self._url}. Start Ollama and try again."
            ) from error
        except httpx.TimeoutException as error:
            raise TransientProviderError("Ollama timed out") from error

        status = response.status_code
        if status == 429 or status >= 500:
            raise TransientProviderError(f"Ollama error {status}")
        if status >= 400:
            raise PermanentProviderError(f"Ollama error {status}: {response.text[:200]}")
        try:
            return str(response.json()["message"]["content"])
        except (ValueError, KeyError, TypeError):
            return ""