from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from services.llm_service import LLMService


@pytest.mark.asyncio
async def test_local_summarize_respects_bounds_and_extracts_key_sentences():
    service = LLMService(mode="local")
    text = (
        "FastAPI is a high-performance Python framework for building REST APIs. "
        "It relies on Pydantic models for strict request and response validation. "
        "Teams deploy FastAPI microservices inside Docker containers for cloud portability. "
        "Automated testing with pytest ensures every endpoint behaves reliably."
    )

    result = await service.summarize_text(text, max_length=180, max_sentences=2)

    assert result.mode == "local"
    assert len(result.summary) <= 180
    assert result.compression_ratio < 1.0
    assert "FastAPI" in result.summary


@pytest.mark.asyncio
async def test_local_qa_grounds_answer_and_rejects_unanswerable_question():
    service = LLMService(mode="local")
    context = (
        "The ingestion pipeline runs every 15 minutes using Python workers. "
        "Processed records are stored in PostgreSQL and exposed through FastAPI."
    )

    answered = await service.answer_question(
        context=context,
        question="How often does the ingestion pipeline run?",
    )
    assert answered.mode == "local"
    assert "15 minutes" in answered.answer
    assert answered.confidence >= 0.5
    assert answered.supporting_sentence is not None

    unanswered = await service.answer_question(
        context=context,
        question="What is the company stock ticker symbol?",
    )
    assert "insufficient information" in unanswered.answer.lower()
    assert unanswered.confidence < 0.2
    assert unanswered.supporting_sentence is None


@pytest.mark.asyncio
async def test_openai_mode_uses_async_client():
    fake_client = SimpleNamespace()
    fake_create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Concise OpenAI summary."))]
        )
    )
    fake_client.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create))

    service = LLMService(api_key="test-key", model="gpt-4o-mini", mode="openai", client=fake_client)
    result = await service.summarize_text(
        "FastAPI powers modern AI microservices with asynchronous Python handlers.",
        max_length=100,
    )

    assert result.mode == "openai"
    assert result.summary == "Concise OpenAI summary."
    assert fake_create.await_count == 1
