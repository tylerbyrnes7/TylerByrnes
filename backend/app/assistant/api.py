
"""Provider-independent assistant endpoints."""

from fastapi import APIRouter, HTTPException, Request

from backend.app.assistant.schemas import ChatRequest, ChatResponse
from backend.app.runtimes.errors import (
    RuntimeExecutionError,
    RuntimeUnavailableError,
)
from backend.app.runtimes.registry import (
    RuntimeCapabilityError,
    RuntimeNotFoundError,
)

router = APIRouter(prefix="/api/v1/assistant", tags=["assistant"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: Request, payload: ChatRequest) -> ChatResponse:
    """Execute a chat request through the runtime registry."""

    registry = request.app.state.runtime_registry

    try:
        runtime = registry.get_chat_runtime("ollama")

        result = await runtime.chat(
            model=payload.model,
            message=payload.message,
            system=payload.system,
            temperature=payload.temperature,
        )

    except RuntimeNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="The requested AI runtime is not registered.",
        ) from None

    except RuntimeCapabilityError:
        raise HTTPException(
            status_code=503,
            detail="The requested AI runtime does not support chat.",
        ) from None

    except RuntimeUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="The requested AI runtime is unavailable.",
        ) from None

    except RuntimeExecutionError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from None

    return ChatResponse(**result)
