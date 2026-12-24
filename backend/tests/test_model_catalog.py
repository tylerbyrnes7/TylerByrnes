"""Tests for model catalogue and Hugging Face discovery."""

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.models import api as models_api
from backend.app.models.api import router
from backend.app.models.catalog import get_model_by_id, search_models
from backend.app.models.schemas import ModelCompatibilityResult


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_list_models_returns_catalogue() -> None:
    response = _client().get("/api/v1/models")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 3
    assert len(payload["items"]) == 3


def test_model_detail_returns_existing_model() -> None:
    response = _client().get(
        "/api/v1/models/qwen2.5-3b-instruct-q4"
    )

    assert response.status_code == 200
    assert response.json()["family"] == "Qwen"


def test_model_detail_returns_404_for_unknown_model() -> None:
    response = _client().get("/api/v1/models/not-a-real-model")

    assert response.status_code == 404


def test_search_filters_by_task_and_family() -> None:
    results = search_models(task="code", family="qwen")

    assert len(results) == 2
    assert all(model.family == "Qwen" for model in results)


def test_search_filters_by_text_and_parameter_count() -> None:
    results = search_models(query="llama", max_parameters=3.0)

    assert len(results) == 1
    assert results[0].model_id == "llama-3.2-3b-instruct-q4"


def test_search_endpoint_supports_pagination() -> None:
    response = _client().get(
        "/api/v1/models/search?task=chat&offset=1&limit=1"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 3
    assert len(payload["items"]) == 1
    assert payload["offset"] == 1


def test_catalog_lookup_returns_none_for_unknown_id() -> None:
    assert get_model_by_id("missing-model") is None


def test_huggingface_discovery_endpoint(monkeypatch) -> None:
    def fake_search(query: str, limit: int) -> list[dict]:
        assert query == "qwen"
        assert limit == 5

        return [
            {
                "repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
                "author": "Qwen",
                "pipeline_tag": "text-generation",
                "library_name": "transformers",
                "tags": ["code", "qwen"],
            }
        ]

    monkeypatch.setattr(
        models_api,
        "search_huggingface_models",
        fake_search,
    )

    response = _client().get(
        "/api/v1/models/discover?q=qwen&limit=5"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["query"] == "qwen"
    assert payload["total"] == 1
    assert payload["items"][0]["repo_id"] == (
        "Qwen/Qwen2.5-Coder-3B-Instruct"
    )


def test_huggingface_details_endpoint(monkeypatch) -> None:
    def fake_details(repo_id: str) -> dict:
        assert repo_id == "Qwen/Qwen2.5-3B-Instruct"

        return {
            "repo_id": repo_id,
            "revision": "test-revision",
            "pipeline_tag": "text-generation",
            "library_name": "transformers",
            "license": "other",
            "files": [],
            "total_weight_size_bytes": 1000,
        }

    monkeypatch.setattr(
        models_api,
        "get_huggingface_model_details",
        fake_details,
    )

    response = _client().get(
        "/api/v1/models/discover/Qwen/Qwen2.5-3B-Instruct"
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["repo_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert payload["revision"] == "test-revision"
    assert payload["total_weight_size_bytes"] == 1000


def test_normalized_huggingface_endpoint(monkeypatch) -> None:
    def fake_details(repo_id: str) -> dict:
        assert repo_id == "Qwen/Qwen2.5-3B-Instruct"

        return {
            "repo_id": repo_id,
            "revision": "test-revision",
            "pipeline_tag": "text-to-speech",
            "library_name": "transformers",
            "license": "apache-2.0",
            "files": [
                {
                    "filename": "model.safetensors",
                    "size_bytes": 2_000_000_000,
                },
            ],
        }

    monkeypatch.setattr(
        models_api,
        "get_huggingface_model_details",
        fake_details,
    )

    response = _client().get(
        "/api/v1/models/discover/normalized/"
        "Qwen/Qwen2.5-3B-Instruct"
    )

    assert response.status_code == 200
    payload = response.json()

    assert payload["repo_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert payload["repository_owner"] == "Qwen"
    assert payload["repository_url"] == (
        "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct"
    )
    assert payload["available_formats"] == ["safetensors"]
    assert payload["model_size_bytes"] == 2_000_000_000
    assert payload["supported_tasks"] == ["text_to_speech"]
    assert payload["parameter_count_billions"] is None
    assert payload["context_length"] is None
    assert payload["quantization"] is None


def test_normalized_huggingface_endpoint_rejects_invalid_metadata(
    monkeypatch,
) -> None:
    def fake_details(repo_id: str) -> dict:
        return {
            "files": [],
        }

    monkeypatch.setattr(
        models_api,
        "get_huggingface_model_details",
        fake_details,
    )

    response = _client().get(
        "/api/v1/models/discover/normalized/example/model"
    )

    assert response.status_code == 400
    assert "repo_id" in response.json()["detail"]


def test_normalized_huggingface_endpoint_handles_provider_failure(
    monkeypatch,
) -> None:
    def failing_details(repo_id: str) -> dict:
        raise RuntimeError("Simulated Hugging Face outage")

    monkeypatch.setattr(
        models_api,
        "get_huggingface_model_details",
        failing_details,
    )

    response = _client().get(
        "/api/v1/models/discover/normalized/example/model"
    )

    assert response.status_code == 502
    assert "Hugging Face" in response.json()["detail"]


def test_huggingface_discovery_rejects_empty_query() -> None:
    response = _client().get("/api/v1/models/discover?q=")

    assert response.status_code == 422


def test_huggingface_discovery_handles_provider_failure(
    monkeypatch,
) -> None:
    def failing_search(query: str, limit: int) -> list[dict]:
        raise RuntimeError("Simulated Hugging Face outage")

    monkeypatch.setattr(
        models_api,
        "search_huggingface_models",
        failing_search,
    )

    response = _client().get(
        "/api/v1/models/discover?q=qwen"
    )

    assert response.status_code == 502


def test_compatibility_uses_configured_gpu_settings_when_reserve_omitted(
    monkeypatch,
) -> None:
    captured: dict = {}

    settings = SimpleNamespace(
        gpu_vram_reserve_mb=1536,
        gpu_runtime_overhead_mb=768,
    )

    def fake_assess(
        model,
        hardware,
        execution_method,
        **kwargs,
    ) -> ModelCompatibilityResult:
        captured.update(kwargs)

        return ModelCompatibilityResult(
            model_id=model.model_id,
            status="compatible",
            execution_method=execution_method,
        )

    monkeypatch.setattr(
        models_api,
        "get_settings",
        lambda: settings,
    )
    monkeypatch.setattr(
        models_api,
        "detect_hardware",
        lambda: object(),
    )
    monkeypatch.setattr(
        models_api,
        "assess_model_compatibility",
        fake_assess,
    )

    response = _client().post(
        "/api/v1/models/qwen2.5-3b-instruct-q4/compatibility",
        json={"execution_method": "gpu"},
    )

    assert response.status_code == 200
    assert captured["vram_reserve_mb"] == 1536
    assert captured["gpu_runtime_overhead_mb"] == 768


def test_compatibility_uses_explicit_vram_reserve_override(
    monkeypatch,
) -> None:
    captured: dict = {}

    settings = SimpleNamespace(
        gpu_vram_reserve_mb=1536,
        gpu_runtime_overhead_mb=768,
    )

    def fake_assess(
        model,
        hardware,
        execution_method,
        **kwargs,
    ) -> ModelCompatibilityResult:
        captured.update(kwargs)

        return ModelCompatibilityResult(
            model_id=model.model_id,
            status="compatible",
            execution_method=execution_method,
        )

    monkeypatch.setattr(
        models_api,
        "get_settings",
        lambda: settings,
    )
    monkeypatch.setattr(
        models_api,
        "detect_hardware",
        lambda: object(),
    )
    monkeypatch.setattr(
        models_api,
        "assess_model_compatibility",
        fake_assess,
    )

    response = _client().post(
        "/api/v1/models/qwen2.5-3b-instruct-q4/compatibility",
        json={
            "execution_method": "gpu",
            "vram_reserve_mb": 2048,
        },
    )

    assert response.status_code == 200
    assert captured["vram_reserve_mb"] == 2048
    assert captured["gpu_runtime_overhead_mb"] == 768
