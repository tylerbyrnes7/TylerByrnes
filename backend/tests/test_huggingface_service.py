"""Tests for the Hugging Face Hub integration."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from backend.app.models.services import huggingface


def test_get_model_details_reads_config(
    monkeypatch,
    tmp_path: Path,
) -> None:
    config = {
        "model_type": "qwen2",
        "num_hidden_layers": 36,
        "hidden_size": 2048,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    api = Mock()
    api.model_info.return_value = SimpleNamespace(
        id="Qwen/Qwen2.5-3B-Instruct",
        sha="revision-123",
        pipeline_tag="text-generation",
        library_name="transformers",
        card_data=SimpleNamespace(license="apache-2.0"),
        siblings=[
            SimpleNamespace(
                rfilename="config.json",
                size=config_path.stat().st_size,
            ),
            SimpleNamespace(
                rfilename="model.safetensors",
                size=1024,
            ),
        ],
    )

    monkeypatch.setattr(
        huggingface,
        "HfApi",
        lambda: api,
    )
    monkeypatch.setattr(
        huggingface,
        "hf_hub_download",
        lambda **kwargs: str(config_path),
    )

    result = huggingface.get_huggingface_model_details(
        "Qwen/Qwen2.5-3B-Instruct"
    )

    assert result["repo_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert result["revision"] == "revision-123"
    assert result["config"] == config

    api.model_info.assert_called_once_with(
        "Qwen/Qwen2.5-3B-Instruct",
        files_metadata=True,
    )


def test_config_is_not_downloaded_when_missing(
    monkeypatch,
) -> None:
    api = Mock()
    api.model_info.return_value = SimpleNamespace(
        id="example/model",
        sha="revision-123",
        pipeline_tag=None,
        library_name=None,
        card_data=None,
        siblings=[],
    )

    download = Mock()

    monkeypatch.setattr(huggingface, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface, "hf_hub_download", download)

    result = huggingface.get_huggingface_model_details("example/model")

    assert result["config"] is None
    download.assert_not_called()


def test_config_is_not_downloaded_when_too_large(
    monkeypatch,
) -> None:
    api = Mock()
    api.model_info.return_value = SimpleNamespace(
        id="example/model",
        sha="revision-123",
        pipeline_tag=None,
        library_name=None,
        card_data=None,
        siblings=[
            SimpleNamespace(
                rfilename="config.json",
                size=huggingface.MAX_CONFIG_SIZE_BYTES + 1,
            ),
        ],
    )

    download = Mock()

    monkeypatch.setattr(huggingface, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface, "hf_hub_download", download)

    result = huggingface.get_huggingface_model_details("example/model")

    assert result["config"] is None
    download.assert_not_called()


def test_config_download_uses_pinned_revision(
    monkeypatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text('{"model_type": "qwen2"}', encoding="utf-8")

    api = Mock()
    api.model_info.return_value = SimpleNamespace(
        id="example/model",
        sha="fixed-revision",
        pipeline_tag=None,
        library_name=None,
        card_data=None,
        siblings=[
            SimpleNamespace(
                rfilename="config.json",
                size=config_path.stat().st_size,
            ),
        ],
    )

    download = Mock(return_value=str(config_path))

    monkeypatch.setattr(huggingface, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface, "hf_hub_download", download)

    huggingface.get_huggingface_model_details("example/model")

    download.assert_called_once_with(
        repo_id="example/model",
        filename="config.json",
        revision="fixed-revision",
    )