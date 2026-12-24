
"""Tests for Hugging Face model metadata normalization."""

import pytest

from backend.app.models.services.normalization import (
    normalize_huggingface_model,
)


def test_normalize_safetensors_repository() -> None:
    details = {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "test-revision",
        "pipeline_tag": "text-generation",
        "library_name": "transformers",
        "license": "other",
        "files": [
            {
                "filename": "model-00001.safetensors",
                "size_bytes": 4_000_000_000,
            },
            {
                "filename": "model-00002.safetensors",
                "size_bytes": 2_000_000_000,
            },
        ],
    }

    profile = normalize_huggingface_model(details)

    assert profile["repo_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert profile["repository_owner"] == "Qwen"
    assert profile["available_formats"] == ["safetensors"]
    assert profile["model_size_bytes"] == 6_000_000_000
    assert profile["supported_tasks"] == []
    assert profile["parameter_count_billions"] is None
    assert profile["context_length"] is None
    assert profile["quantization"] is None
    assert profile["metadata_status"] == "partially_verified"


def test_normalize_gguf_repository() -> None:
    details = {
        "repo_id": "bartowski/Qwen-Coder-GGUF",
        "pipeline_tag": "text-generation",
        "files": [
            {
                "filename": "model-Q4_K_M.gguf",
                "size_bytes": 2_000_000_000,
            },
        ],
    }

    profile = normalize_huggingface_model(details)

    assert profile["available_formats"] == ["gguf"]
    assert profile["model_size_bytes"] == 2_000_000_000
    assert profile["repository_owner"] == "bartowski"
    assert profile["quantization"] is None


def test_normalize_uses_repository_owner_from_search_result() -> None:
    details = {
        "repo_id": "community/model-copy",
        "files": [],
    }
    search_result = {
        "author": "community",
    }

    profile = normalize_huggingface_model(details, search_result)

    assert profile["repository_owner"] == "community"


def test_normalize_maps_known_pipeline_tasks() -> None:
    details = {
        "repo_id": "example/tts-model",
        "pipeline_tag": "text-to-speech",
        "files": [],
    }

    profile = normalize_huggingface_model(details)

    assert profile["supported_tasks"] == ["text_to_speech"]


def test_normalize_unknown_pipeline_task() -> None:
    details = {
        "repo_id": "example/text-model",
        "pipeline_tag": "text-generation",
        "files": [],
    }

    profile = normalize_huggingface_model(details)

    assert profile["supported_tasks"] == []


def test_normalize_rejects_missing_repository_id() -> None:
    with pytest.raises(ValueError, match="repo_id"):
        normalize_huggingface_model({"files": []})


def test_normalize_unknown_file_size() -> None:
    details = {
        "repo_id": "example/model",
        "files": [
            {
                "filename": "model.safetensors",
                "size_bytes": None,
            },
        ],
    }

    profile = normalize_huggingface_model(details)

    assert profile["available_formats"] == ["safetensors"]
    assert profile["model_size_bytes"] is None


def test_normalize_extracts_architecture_metadata() -> None:
    details = {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "config": {
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "num_hidden_layers": 36,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "max_position_embeddings": 32768,
        },
        "files": [],
    }

    profile = normalize_huggingface_model(details)

    assert profile["model_type"] == "qwen2"
    assert profile["architectures"] == ["Qwen2ForCausalLM"]
    assert profile["layer_count"] == 36
    assert profile["hidden_size"] == 2048
    assert profile["attention_head_count"] == 16
    assert profile["kv_head_count"] == 2
    assert profile["head_dimension"] == 128
    assert profile["context_length"] == 32768


def test_normalize_does_not_invent_missing_architecture_metadata() -> None:
    details = {
        "repo_id": "community/unknown-model",
        "config": {
            "model_type": "unknown",
            "num_hidden_layers": 0,
            "hidden_size": None,
        },
        "files": [],
    }

    profile = normalize_huggingface_model(details)

    assert profile["model_type"] == "unknown"
    assert profile["layer_count"] is None
    assert profile["hidden_size"] is None
    assert profile["attention_head_count"] is None
    assert profile["kv_head_count"] is None
    assert profile["head_dimension"] is None
    assert profile["context_length"] is None
