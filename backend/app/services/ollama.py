
"""HTTP adapter for a locally running Ollama instance."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama runtime cannot be reached."""


class OllamaResponseError(RuntimeError):
    """Raised when Ollama returns an invalid or unsuccessful response."""


class OllamaClient:
    """Async HTTP client for a locally running Ollama instance."""

    def __init__(self, base_url: str, timeout_seconds: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a request and validate Ollama's JSON response."""

        url = f"{self.base_url}{path}"

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
            ) as client:
                response = await client.request(
                    method,
                    url,
                    json=payload,
                )

        except httpx.RequestError as exc:
            raise OllamaUnavailableError from exc

        if response.is_error:
            raise OllamaResponseError(
                f"Local model runtime returned HTTP {response.status_code}."
            )

        try:
            result = response.json()
        except ValueError as exc:
            raise OllamaResponseError(
                "Local model runtime returned invalid JSON."
            ) from exc

        if not isinstance(result, dict):
            raise OllamaResponseError(
                "Local model runtime returned an unexpected response."
            )

        return result

    async def get_version(self) -> dict[str, Any]:
        """Retrieve the installed Ollama runtime version."""

        return await self._request_json("GET", "/api/version")

    async def list_models(self) -> dict[str, Any]:
        """List models currently installed in Ollama."""

        result = await self._request_json("GET", "/api/tags")

        if not isinstance(result.get("models"), list):
            raise OllamaResponseError(
                "Local model runtime returned an invalid model list."
            )

        return result

    async def show_model(self, model: str) -> dict[str, Any]:
        """Retrieve detailed information about an installed model."""

        return await self._request_json(
            "POST",
            "/api/show",
            payload={"model": model},
        )

    async def pull_model(
        self,
        model: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Download a model and yield its progress events."""

        try:
            async with httpx.AsyncClient(timeout=None) as client, client.stream(
                "POST",
                f"{self.base_url}/api/pull",
                json={"model": model, "stream": True},
            ) as response:
                if response.is_error:
                    raise OllamaResponseError(
                        "Local model runtime returned "
                        f"HTTP {response.status_code}."
                    )

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue

                    try:
                        event = json.loads(line)
                    except ValueError as exc:
                        raise OllamaResponseError(
                            "Local model runtime returned invalid "
                            "download progress data."
                        ) from exc

                    if not isinstance(event, dict):
                        raise OllamaResponseError(
                            "Local model runtime returned an "
                            "unexpected download progress event."
                        )

                    yield event

        except httpx.RequestError as exc:
            raise OllamaUnavailableError from exc

    async def delete_model(self, model: str) -> dict[str, Any]:
        """Delete a model without requiring a JSON response body."""

        url = f"{self.base_url}/api/delete"

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
            ) as client:
                response = await client.request(
                    "DELETE",
                    url,
                    json={"model": model},
                )

        except httpx.RequestError as exc:
            raise OllamaUnavailableError from exc

        if response.is_error:
            raise OllamaResponseError(
                f"Local model runtime returned HTTP {response.status_code}."
            )

        # Ollama may return an empty response after successful deletion.
        return {}

    async def chat(
        self,
        *,
        model: str,
        message: str,
        system: str | None = None,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        """Send a non-streaming chat request to a local model."""

        messages: list[dict[str, str]] = []

        if system:
            messages.append({"role": "system", "content": system})

        messages.append({"role": "user", "content": message})

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
            ) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "options": {"temperature": temperature},
                    },
                )
        except httpx.RequestError as exc:
            raise OllamaUnavailableError from exc

        if response.is_error:
            raise OllamaResponseError(
                f"Local model runtime returned HTTP {response.status_code}."
            )

        try:
            payload = response.json()
            answer = payload["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise OllamaResponseError(
                "Local model runtime returned an unexpected response."
            ) from exc

        if not isinstance(answer, str):
            raise OllamaResponseError(
                "Local model runtime returned a non-text response."
            )

        return {
            "model": payload.get("model", model),
            "response": answer,
            "done": bool(payload.get("done", True)),
            "total_duration": payload.get("total_duration"),
        }
