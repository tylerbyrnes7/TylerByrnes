
"""Ollama implementation of TylerByrnes runtime interfaces."""

from collections.abc import AsyncIterator
from typing import Any

from backend.app.runtimes.errors import (
    RuntimeExecutionError,
    RuntimeUnavailableError,
)
from backend.app.services.ollama import (
    OllamaClient,
    OllamaResponseError,
    OllamaUnavailableError,
)


class OllamaAdapter:
    """Adapt the Ollama client to TylerByrnes runtime interfaces."""

    runtime_id = "ollama"

    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    @property
    def capabilities(self) -> frozenset[str]:
        """Return capabilities supported by Ollama."""

        return frozenset({"chat", "model_management", "local_inference"})

    async def health(self) -> dict[str, Any]:
        """Check Ollama availability and retrieve its version."""

        try:
            result = await self.client.get_version()
        except OllamaUnavailableError as exc:
            raise RuntimeUnavailableError(
                "The local Ollama runtime is unavailable."
            ) from exc
        except OllamaResponseError as exc:
            raise RuntimeExecutionError(
                "Ollama returned an invalid health response."
            ) from exc

        return {
            "runtime": self.runtime_id,
            "available": True,
            "version": result.get("version"),
        }

    async def chat(
        self,
        *,
        model: str,
        message: str,
        system: str | None = None,
        temperature: float = 0.7,
    ) -> dict[str, Any]:
        """Execute a chat request through Ollama."""

        try:
            return await self.client.chat(
                model=model,
                message=message,
                system=system,
                temperature=temperature,
            )
        except OllamaUnavailableError as exc:
            raise RuntimeUnavailableError(
                "The local Ollama runtime is unavailable."
            ) from exc
        except OllamaResponseError as exc:
            raise RuntimeExecutionError(
                "Ollama failed to execute the chat request."
            ) from exc

    async def list_models(self) -> list[dict[str, Any]]:
        """Return normalized models currently installed in Ollama."""

        try:
            result = await self.client.list_models()
        except OllamaUnavailableError as exc:
            raise RuntimeUnavailableError(
                "The local Ollama runtime is unavailable."
            ) from exc
        except OllamaResponseError as exc:
            raise RuntimeExecutionError(
                "Ollama failed to list installed models."
            ) from exc

        normalized_models = []

        for model in result["models"]:
            if not isinstance(model, dict):
                raise RuntimeExecutionError(
                    "Ollama returned an invalid installed model record."
                )

            model_name = model.get("name")

            if not isinstance(model_name, str) or not model_name.strip():
                raise RuntimeExecutionError(
                    "Ollama returned a model without a valid name."
                )

            model_details = model.get("details", {})

            if not isinstance(model_details, dict):
                model_details = {}

            size_bytes = model.get("size")

            if not isinstance(size_bytes, int) or size_bytes < 0:
                size_bytes = None

            normalized_models.append(
                {
                    "runtime_id": self.runtime_id,
                    "model_name": model_name,
                    "size_bytes": size_bytes,
                    "modified_at": model.get("modified_at"),
                    "digest": model.get("digest"),
                    "details": model_details,
                }
            )

        return normalized_models

    async def show_model(self, model: str) -> dict[str, Any]:
        """Return detailed information about an installed Ollama model."""

        try:
            return await self.client.show_model(model)
        except OllamaUnavailableError as exc:
            raise RuntimeUnavailableError(
                "The local Ollama runtime is unavailable."
            ) from exc
        except OllamaResponseError as exc:
            raise RuntimeExecutionError(
                "Ollama failed to inspect the requested model."
            ) from exc

    async def pull_model(
        self,
        model: str,
    ) -> AsyncIterator[dict[str, Any]]:
        """Download an Ollama model and yield progress events."""

        try:
            async for event in self.client.pull_model(model):
                yield event
        except OllamaUnavailableError as exc:
            raise RuntimeUnavailableError(
                "The local Ollama runtime became unavailable during download."
            ) from exc
        except OllamaResponseError as exc:
            raise RuntimeExecutionError(
                "Ollama failed to download the requested model."
            ) from exc

    async def delete_model(self, model: str) -> None:
        """Delete an installed Ollama model."""

        try:
            await self.client.delete_model(model)
        except OllamaUnavailableError as exc:
            raise RuntimeUnavailableError(
                "The local Ollama runtime is unavailable."
            ) from exc
        except OllamaResponseError as exc:
            raise RuntimeExecutionError(
                "Ollama failed to delete the requested model."
            ) from exc


def create_ollama_adapter(base_url: str) -> OllamaAdapter:
    """Create an Ollama adapter using the configured server URL."""

    return OllamaAdapter(OllamaClient(base_url))
