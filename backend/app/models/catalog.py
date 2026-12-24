"""Initial catalogue of local language model profiles."""

from backend.app.models.schemas import ModelMetadata

MODEL_CATALOG: list[ModelMetadata] = [
    ModelMetadata(
        model_id="qwen2.5-3b-instruct-q4",
        name="Qwen 2.5 3B Instruct",
        family="Qwen",
        parameter_count_billions=3.0,
        model_format="gguf",
        quantization="Q4_K_M",
        context_length=32768,
        supported_tasks=["chat", "code", "reasoning"],
        source="Qwen",
        publisher="Alibaba Cloud",
        description="Instruction-tuned language model profile for chat, coding and reasoning.",
        tags=["3b", "instruction-tuned", "general-purpose"],
    ),
    ModelMetadata(
        model_id="llama-3.2-3b-instruct-q4",
        name="Llama 3.2 3B Instruct",
        family="Llama",
        parameter_count_billions=3.0,
        model_format="gguf",
        quantization="Q4_K_M",
        context_length=8192,
        supported_tasks=["chat", "reasoning"],
        source="Meta",
        publisher="Meta",
        description="Instruction-tuned language model profile for chat and reasoning.",
        tags=["3b", "instruction-tuned", "general-purpose"],
    ),
    ModelMetadata(
        model_id="qwen2.5-7b-instruct-q4",
        name="Qwen 2.5 7B Instruct",
        family="Qwen",
        parameter_count_billions=7.0,
        model_format="gguf",
        quantization="Q4_K_M",
        context_length=32768,
        supported_tasks=["chat", "code", "reasoning"],
        source="Qwen",
        publisher="Alibaba Cloud",
        description="Instruction-tuned language model profile for chat, coding and reasoning.",
        tags=["7b", "instruction-tuned", "general-purpose"],
    ),
]


def get_model_by_id(model_id: str) -> ModelMetadata | None:
    """Return a catalogue entry by its unique ID."""

    return next(
        (model for model in MODEL_CATALOG if model.model_id == model_id),
        None,
    )


def list_models() -> list[ModelMetadata]:
    """Return all catalogue entries."""

    return MODEL_CATALOG.copy()


def search_models(
    *,
    query: str | None = None,
    task: str | None = None,
    model_format: str | None = None,
    family: str | None = None,
    max_parameters: float | None = None,
) -> list[ModelMetadata]:
    """Filter catalogue entries using case-insensitive metadata matching."""

    results = list_models()
    normalized_query = query.casefold().strip() if query else None

    if normalized_query:
        results = [
            model
            for model in results
            if normalized_query in " ".join(
                [
                    model.model_id,
                    model.name,
                    model.family,
                    model.publisher or "",
                    model.source or "",
                    model.description or "",
                    " ".join(model.tags),
                ]
            ).casefold()
        ]

    if task:
        results = [
            model for model in results if task in model.supported_tasks
        ]

    if model_format:
        results = [
            model for model in results if model.model_format == model_format
        ]

    if family:
        normalized_family = family.casefold().strip()
        results = [
            model
            for model in results
            if model.family.casefold() == normalized_family
        ]

    if max_parameters is not None:
        results = [
            model
            for model in results
            if model.parameter_count_billions <= max_parameters
        ]

    return results
