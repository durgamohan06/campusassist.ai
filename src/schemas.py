
from pydantic import BaseModel, Field


class Source(BaseModel):

    document_id: str

    title: str


class AssistantResponse(BaseModel):

    answer: str

    sources: list[Source] = Field(
        default_factory=list
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0
    )

    answerable: bool
