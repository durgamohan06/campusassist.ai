
import pytest
from pydantic import ValidationError

from src.schemas import (
    AssistantResponse,
    Source
)


def test_valid_source_schema():

    source = Source(
        document_id="FAC_001",
        title="Campus Library"
    )

    assert source.document_id == "FAC_001"
    assert source.title == "Campus Library"


def test_valid_assistant_response():

    response = AssistantResponse(
        answer="The library is in Block A.",
        sources=[
            Source(
                document_id="FAC_001",
                title="Campus Library"
            )
        ],
        confidence=0.95,
        answerable=True
    )

    assert response.answerable is True
    assert response.confidence == 0.95
    assert len(response.sources) == 1


def test_unanswerable_response():

    response = AssistantResponse(
        answer="Sufficient information is unavailable.",
        sources=[],
        confidence=0.0,
        answerable=False
    )

    assert response.answerable is False
    assert response.sources == []


def test_confidence_cannot_exceed_one():

    with pytest.raises(ValidationError):

        AssistantResponse(
            answer="Test answer",
            sources=[],
            confidence=1.5,
            answerable=True
        )


def test_confidence_cannot_be_negative():

    with pytest.raises(ValidationError):

        AssistantResponse(
            answer="Test answer",
            sources=[],
            confidence=-0.1,
            answerable=False
        )
