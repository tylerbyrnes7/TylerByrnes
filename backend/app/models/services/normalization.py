
"""Normalize Hugging Face metadata into consistent internal profiles."""

import re
from collections.abc import Mapping
from typing import Any

_PIPELINE_TASK_MAP = {
    "automatic-speech-recognition": "speech_to_text",
    "text-to-speech": "text_to_speech",
    "text-to-image": "image_generation",
    "image-to-text": "image_understanding",
    "image-text-to-text": "multimodal",
    "video-text-to-text": "video_understanding",
    "translation": "translation",
    "feature-extraction": "embedding",
}

_FORMAT_EXTENSIONS = {
    ".gguf": "gguf",
    ".safetensors": "safetensors",
    ".onnx": "onnx",
    ".bin": "pytorch",
    ".pt": "pytorch",
    ".pth": "pytorch",
}

_QUANTIZATION_PATTERN = re.compile(
    r"(?i)(?<![a-z0-9])"
    r"(IQ[1-4]_[A-Z]+|Q[2-8]_[A-Z0-9]+|F16|F32|BF16)"
    r"(?![a-z0-9])"
)

_SAFETENSORS_SHARD_PATTERN = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})"
    r"(?:-of-(?P<total>\d{5}))?\.safetensors$",
    re.IGNORECASE,
)


def _positive_int(value: Any) -> int | None:
    """Return a positive integer, excluding booleans and invalid values."""

    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value

    return None


def _get_file_format(filename: str) -> str | None:
    """Identify a model file format from its extension."""

    normalized = filename.lower()

    return next(
        (
            model_format
            for extension, model_format in _FORMAT_EXTENSIONS.items()
            if normalized.endswith(extension)
        ),
        None,
    )


def _get_quantization(filename: str) -> str | None:
    """Extract a recognizable quantization label from a filename."""

    match = _QUANTIZATION_PATTERN.search(filename)

    if match is None:
        return None

    return match.group(1).upper()


def _get_available_formats(files: list[dict[str, Any]]) -> list[str]:
    """Identify model formats from repository filenames."""

    return sorted(
        {
            model_format
            for file in files
            if isinstance(file.get("filename"), str)
            and (
                model_format := _get_file_format(file["filename"])
            ) is not None
        }
    )


def _get_valid_safetensors_shards(
    files: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return files only when they form one complete Safetensors shard set."""

    shards: list[dict[str, Any]] = []
    common_prefix: str | None = None
    declared_total: int | None = None

    for file in files:
        filename = file.get("filename")

        if not isinstance(filename, str):
            return []

        match = _SAFETENSORS_SHARD_PATTERN.fullmatch(filename)

        if match is None:
            return []

        prefix = match.group("prefix").casefold()
        index = int(match.group("index"))
        total_text = match.group("total")
        total = int(total_text) if total_text else None

        if common_prefix is None:
            common_prefix = prefix
        elif prefix != common_prefix:
            return []

        if total is not None:
            if declared_total is None:
                declared_total = total
            elif total != declared_total:
                return []

        size = file.get("size_bytes")

        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size <= 0
        ):
            return []

        shards.append(
            {
                "filename": filename,
                "index": index,
                "size_bytes": size,
            }
        )

    indices = sorted(shard["index"] for shard in shards)

    if indices != list(range(1, len(shards) + 1)):
        return []

    if declared_total is not None and declared_total != len(shards):
        return []

    return sorted(shards, key=lambda shard: shard["index"])


def _build_model_variants(
    files: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build selectable variants, grouping recognized Safetensors shards."""

    variants: list[dict[str, Any]] = []

    safetensors_files = [
        file
        for file in files
        if isinstance(file.get("filename"), str)
        and _get_file_format(file["filename"]) == "safetensors"
    ]

    valid_shards = _get_valid_safetensors_shards(safetensors_files)

    if valid_shards:
        total_size = sum(shard["size_bytes"] for shard in valid_shards)

        variants.append(
            {
                "variant_id": valid_shards[0]["filename"].rsplit(
                    "-", maxsplit=1
                )[0],
                "filenames": [
                    shard["filename"] for shard in valid_shards
                ],
                "format": "safetensors",
                "quantization": None,
                "size_bytes": total_size,
                "size_verified": True,
                "sharded": True,
            }
        )
    else:
        for file in safetensors_files:
            filename = file["filename"]
            size = file.get("size_bytes")

            if (
                not isinstance(size, int)
                or isinstance(size, bool)
                or size < 0
            ):
                size = None

            variants.append(
                {
                    "variant_id": filename,
                    "filenames": [filename],
                    "format": "safetensors",
                    "quantization": _get_quantization(filename),
                    "size_bytes": size,
                    "size_verified": size is not None,
                    "sharded": False,
                }
            )

    for file in files:
        filename = file.get("filename")

        if not isinstance(filename, str):
            continue

        model_format = _get_file_format(filename)

        if model_format is None or model_format == "safetensors":
            continue

        size = file.get("size_bytes")

        if (
            not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
        ):
            size = None

        variants.append(
            {
                "variant_id": filename,
                "filenames": [filename],
                "format": model_format,
                "quantization": _get_quantization(filename),
                "size_bytes": size,
                "size_verified": size is not None,
                "sharded": False,
            }
        )

    return variants


def _get_total_weight_size(
    files: list[dict[str, Any]],
) -> int | None:
    """Return size only when the repository has one unambiguous variant."""

    variants = _build_model_variants(files)

    if len(variants) != 1:
        return None

    size = variants[0]["size_bytes"]

    if (
        not isinstance(size, int)
        or isinstance(size, bool)
        or size <= 0
    ):
        return None

    return size


def _get_architecture_metadata(
    config: Any,
) -> dict[str, Any]:
    """Extract architecture fields without guessing missing metadata."""

    if not isinstance(config, Mapping):
        config = {}

    model_type = config.get("model_type")

    if not isinstance(model_type, str) or not model_type.strip():
        model_type = None

    architectures = config.get("architectures")

    if (
        not isinstance(architectures, list)
        or not all(
            isinstance(item, str) and item.strip()
            for item in architectures
        )
    ):
        architectures = None

    layer_count = _positive_int(config.get("num_hidden_layers"))
    hidden_size = _positive_int(config.get("hidden_size"))
    attention_head_count = _positive_int(
        config.get("num_attention_heads")
    )
    kv_head_count = _positive_int(config.get("num_key_value_heads"))

    head_dimension = _positive_int(config.get("head_dim"))

    if (
        head_dimension is None
        and hidden_size is not None
        and attention_head_count is not None
        and hidden_size % attention_head_count == 0
    ):
        head_dimension = hidden_size // attention_head_count

    context_length = _positive_int(
        config.get("max_position_embeddings")
    )

    return {
        "model_type": model_type,
        "architectures": architectures,
        "layer_count": layer_count,
        "hidden_size": hidden_size,
        "attention_head_count": attention_head_count,
        "kv_head_count": kv_head_count,
        "head_dimension": head_dimension,
        "context_length": context_length,
    }


def normalize_huggingface_model(
    details: Mapping[str, Any],
    search_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a normalized profile without inventing missing metadata."""

    repo_id = details.get("repo_id")

    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError("Repository metadata must contain a valid repo_id.")

    search_data = search_result or {}
    files_value = details.get("files", [])
    files = (
        [file for file in files_value if isinstance(file, dict)]
        if isinstance(files_value, list)
        else []
    )

    pipeline_tag = details.get("pipeline_tag")
    supported_tasks = (
        [_PIPELINE_TASK_MAP[pipeline_tag]]
        if isinstance(pipeline_tag, str)
        and pipeline_tag in _PIPELINE_TASK_MAP
        else []
    )

    repository_owner = search_data.get("author")

    if not isinstance(repository_owner, str) or not repository_owner:
        repository_owner = repo_id.split("/", maxsplit=1)[0]

    return {
        "repo_id": repo_id,
        "name": repo_id.rsplit("/", maxsplit=1)[-1],
        "repository_owner": repository_owner,
        "repository_url": f"https://huggingface.co/{repo_id}",
        "revision": details.get("revision"),
        "pipeline_tag": pipeline_tag,
        "library_name": details.get("library_name"),
        "license": details.get("license"),
        "supported_tasks": supported_tasks,
        "available_formats": _get_available_formats(files),
        "model_variants": _build_model_variants(files),
        "model_size_bytes": _get_total_weight_size(files),
        "parameter_count_billions": None,
        "quantization": None,
        "metadata_status": "partially_verified",
        "files": files,
        **_get_architecture_metadata(details.get("config")),
    }
