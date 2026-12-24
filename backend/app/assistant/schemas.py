"""Request and response schemas for the local AI assistant."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=100_000)
    system: str | None = Field(default=None, max_length=20_000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class ChatResponse(BaseModel):
    model: str
    response: str
    done: bool
    total_duration: int | None = None
