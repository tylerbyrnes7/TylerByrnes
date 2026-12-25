"""Data schemas for AI model metadata, discovery and compatibility."""

from typing import Literal

from pydantic import BaseModel, Field

ModelTask = Literal[
    "chat",
    "code",
    "reasoning",
    "embedding",
    "classification",
    "speech_to_text",
    "text_to_speech",
    "audio_generation",
    "image_generation",
    "image_understanding",
    "video_understanding",
    "multimodal",
    "translation",
]

ModelFormat = Literal[
    "gguf",
    "safetensors",
    "ollama",
    "onnx",
    "pytorch",
]

Quantization = Literal[
    "F16",
    "BF16",
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "Q4_0",
    "Q3_K_M",
    "Q2_K",
]

ExecutionMethod = Literal[
    "gpu",
    "cpu",
    "hybrid",
]


def default_execution_methods() -> list[ExecutionMethod]:
    """Return the default supported execution methods."""
    return ["cpu", "gpu", "hybrid"]


class ModelMetadata(BaseModel):
    """Describes a locally available or catalogue-listed AI model."""

    model_id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=200)
    family: str = Field(min_length=1, max_length=100)
    parameter_count_billions: float = Field(gt=0)

    model_format: ModelFormat
    quantization: Quantization | None = None
    model_size_bytes: int | None = Field(default=None, gt=0)
    context_length: int = Field(gt=0)

    # Architecture metadata needed by the advisory KV-cache estimator.
    layer_count: int | None = Field(default=None, gt=0)
    kv_head_count: int | None = Field(default=None, gt=0)
    head_dimension: int | None = Field(default=None, gt=0)
    kv_cache_bytes_per_element: int = Field(default=2, gt=0)

    # Conservative allowance for the inference runtime.
    runtime_overhead_mb: int = Field(default=1024, ge=0)

    supported_tasks: list[ModelTask] = Field(min_length=1)
    supported_execution_methods: list[ExecutionMethod] = Field(
        default_factory=default_execution_methods
    )

    source: str | None = None

    publisher: str | None = None
    repository_url: str | None = None
    license: str | None = None
    description: str | None = None
    tags: list[str] = Field(default_factory=list)

    metadata_status: Literal[
        "verified",
        "partially_verified",
        "unverified",
    ] = "unverified"

    metadata_source_url: str | None = None
    metadata_revision: str | None = None
    metadata_verified_at: str | None = None

    huggingface_repo_id: str | None = None
    library_name: str | None = None
    pipeline_tag: str | None = None


class ModelCatalogResponse(BaseModel):
    """Paginated result returned by model catalogue discovery."""

    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(gt=0)
    items: list[ModelMetadata]


class ExecutionMemoryEstimate(BaseModel):
    """Estimated memory requirements for one execution strategy."""

    estimated_ram_mb: int = Field(ge=0)
    estimated_vram_mb: int = Field(ge=0)


class ModelResourceEstimate(BaseModel):
    """Estimated resources needed to execute a model."""

    model_id: str
    estimated_weight_memory_mb: int = Field(ge=0)
    estimated_kv_cache_mb: int = Field(ge=0)
    estimated_runtime_overhead_mb: int = Field(ge=0)

    # Additional GPU-specific runtime memory allowance.
    estimated_gpu_runtime_overhead_mb: int = Field(default=0, ge=0)

    # These totals represent the default hybrid allocation.
    # Use cpu_execution or gpu_execution for those strategies.
    estimated_total_ram_mb: int = Field(ge=0)
    estimated_total_vram_mb: int = Field(ge=0)

    context_length: int
    batch_size: int = Field(default=1, ge=1)

    cpu_execution: ExecutionMemoryEstimate | None = None
    gpu_execution: ExecutionMemoryEstimate | None = None
    hybrid_execution: ExecutionMemoryEstimate | None = None

    hybrid_gpu_offload_layers: int | None = Field(default=None, ge=0)
    hybrid_total_layers: int | None = Field(default=None, ge=0)

    estimate_confidence: Literal["approximate", "incomplete"] = "approximate"


class ModelCompatibilityRequest(BaseModel):
    """Options for checking whether a model fits the current machine."""

    execution_method: ExecutionMethod
    context_length: int | None = Field(default=None, gt=0)
    batch_size: int = Field(default=1, ge=1, le=128)

    # Memory intentionally kept free for the OS and other applications.
    ram_reserve_mb: int = Field(default=1024, ge=0)
    vram_reserve_mb: int | None = Field(default=None, ge=0)


class ModelCompatibilityResult(BaseModel):
    """Advisory compatibility result for a model and execution method."""

    model_id: str
    status: Literal[
        "recommended",
        "compatible",
        "limited",
        "incompatible",
        "unknown",
    ]

    execution_method: ExecutionMethod | None = None
    ram_sufficient: bool | None = None
    vram_sufficient: bool | None = None

    estimated_resources: ModelResourceEstimate | None = None

    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
