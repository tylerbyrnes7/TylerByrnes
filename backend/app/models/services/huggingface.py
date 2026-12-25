"""Read-only integration with the public Hugging Face Hub."""

import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

_WEIGHT_EXTENSIONS = (
    ".safetensors",
    ".bin",
    ".gguf",
    ".onnx",
    ".pt",
    ".pth",
)

MAX_CONFIG_SIZE_BYTES = 1_000_000


def _file_size_bytes(file: Any) -> int | None:
    """Return a file's size, including its LFS size when necessary."""

    size = getattr(file, "size", None)

    if size is None:
        lfs = getattr(file, "lfs", None)
        size = getattr(lfs, "size", None)

    return size if isinstance(size, int) and size >= 0 else None


def _read_model_config(
    repo_id: str,
    revision: str | None,
    config_size_bytes: int | None,
) -> dict[str, Any] | None:
    """Read a small config.json without downloading model weights."""

    if revision is None:
        return None

    if config_size_bytes is None:
        return None

    if config_size_bytes > MAX_CONFIG_SIZE_BYTES:
        return None

    try:
        config_path = hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            revision=revision,
        )

        path = Path(config_path)

        if path.stat().st_size > MAX_CONFIG_SIZE_BYTES:
            return None

        config = json.loads(path.read_text(encoding="utf-8"))

    except (
        OSError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
    ):
        return None


    return config if isinstance(config, dict) else None


def search_huggingface_models(
    query: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search public Hugging Face repositories."""

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100.")

    api = HfApi()

    models = api.list_models(
        search=query.strip(),
        limit=limit,
        full=True,
        cardData=True,
    )

    return [
        {
            "repo_id": model.id,
            "author": getattr(model, "author", None),
            "pipeline_tag": getattr(model, "pipeline_tag", None),
            "library_name": getattr(model, "library_name", None),
            "tags": list(getattr(model, "tags", None) or []),
        }
        for model in models
    ]


def get_huggingface_model_details(repo_id: str) -> dict[str, Any]:
    """Retrieve repository metadata and safely read its model config."""

    if not repo_id.strip():
        raise ValueError("Repository ID cannot be empty.")

    api = HfApi()

    info = api.model_info(
        repo_id.strip(),
        files_metadata=True,
    )

    files: list[dict[str, Any]] = []
    total_weight_size_bytes = 0
    known_weight_sizes = True
    config_size_bytes: int | None = None

    for file in info.siblings or []:
        filename = file.rfilename
        size = _file_size_bytes(file)

        files.append(
            {
                "filename": filename,
                "size_bytes": size,
            }
        )

        if filename == "config.json":
            config_size_bytes = size

        if filename.lower().endswith(_WEIGHT_EXTENSIONS):
            if size is None:
                known_weight_sizes = False
            else:
                total_weight_size_bytes += size

    card_data = getattr(info, "card_data", None)

    config = _read_model_config(
        repo_id=info.id,
        revision=info.sha,
        config_size_bytes=config_size_bytes,
    )

    return {
        "repo_id": info.id,
        "revision": info.sha,
        "pipeline_tag": getattr(info, "pipeline_tag", None),
        "library_name": getattr(info, "library_name", None),
        "license": getattr(card_data, "license", None),
        "files": files,
        "total_weight_size_bytes": (
            total_weight_size_bytes if known_weight_sizes else None
        ),
        "config": config,
    }
