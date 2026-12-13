
import json

import pytest

from app.retrieval import answer_generator


UNKNOWN = answer_generator.UNKNOWN_ANSWER

SAMPLE_CHUNKS = [
    {
        "chunk_id": 6,
        "document": "source.pdf",
        "page": 4,
        "text": (
            "Participants reported that answers were easier to verify "
            "when each response included a page reference."
        ),
    }
]


@pytest.mark.asyncio
async def test_unsupported_question_abstains(monkeypatch):
    async def mock_completion(**kwargs):
        return "gemini", json.dumps({
            "supported": False,
            "answer": UNKNOWN,
            "citations": [],
        })

    monkeypatch.setattr(
        answer_generator,
        "route_completion",
        mock_completion,
    )

    result = await answer_generator.generate_answer(
        "How many people participated in the pilot study?",
        SAMPLE_CHUNKS,
    )

    assert result["found"] is False
    assert result["answer"] == UNKNOWN
    assert result["citations"] == []


@pytest.mark.asyncio
async def test_supported_answer_with_valid_quote(monkeypatch):
    quote = (
        "Participants reported that answers were easier to verify "
        "when each response included a page reference."
    )

    async def mock_completion(**kwargs):
        return "gemini", json.dumps({
            "supported": True,
            "answer": "Answers were easier to verify with page references.",
            "citations": [{"page": 4, "quote": quote}],
        })

    monkeypatch.setattr(
        answer_generator,
        "route_completion",
        mock_completion,
    )

    result = await answer_generator.generate_answer(
        "Why were answers easier to verify?",
        SAMPLE_CHUNKS,
    )

    assert result["found"] is True
    assert "easier to verify" in result["answer"]
    assert result["citations"][0]["page"] == 4
    assert result["citations"][0]["quote"] == quote


@pytest.mark.asyncio
async def test_invalid_quote_causes_abstention(monkeypatch):
    async def mock_completion(**kwargs):
        return "gemini", json.dumps({
            "supported": True,
            "answer": "The pilot had 20 participants.",
            "citations": [
                {
                    "page": 4,
                    "quote": "The pilot had 20 participants.",
                }
            ],
        })

    monkeypatch.setattr(
        answer_generator,
        "route_completion",
        mock_completion,
    )

    result = await answer_generator.generate_answer(
        "How many people participated in the pilot study?",
        SAMPLE_CHUNKS,
    )

    assert result["found"] is False
    assert result["answer"] == UNKNOWN
    assert result["citations"] == []


@pytest.mark.asyncio
async def test_missing_support_decision_causes_abstention(monkeypatch):
    async def mock_completion(**kwargs):
        return "gemini", json.dumps({
            "answer": "Answers were easier to verify.",
            "citations": [],
        })

    monkeypatch.setattr(
        answer_generator,
        "route_completion",
        mock_completion,
    )

    result = await answer_generator.generate_answer(
        "Why were answers easier to verify?",
        SAMPLE_CHUNKS,
    )

    assert result["found"] is False
    assert result["answer"] == UNKNOWN


@pytest.mark.asyncio
async def test_empty_evidence_abstains_without_llm_call(monkeypatch):
    async def unexpected_completion(**kwargs):
        pytest.fail("LLM should not be called without evidence.")

    monkeypatch.setattr(
        answer_generator,
        "route_completion",
        unexpected_completion,
    )

    result = await answer_generator.generate_answer(
        "How many people participated?",
        [],
    )

    assert result["found"] is False
    assert result["answer"] == UNKNOWN
    assert result["citations"] == []
