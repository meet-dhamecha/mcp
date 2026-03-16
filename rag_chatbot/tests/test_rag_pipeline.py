"""
Unit tests for RAG pipeline utility functions.
Uses mocks for Redis and the LLM client to avoid real network calls.
"""
import json
import pytest
from unittest.mock import MagicMock, patch


# ─────────────────────────────────────────────────────────────
# _build_context — pure function
# ─────────────────────────────────────────────────────────────

def test_build_context_with_page():
    from app.services.rag_pipeline import _build_context
    from app.models.schemas import Source

    sources = [
        Source(
            document_id="doc-1",
            document_name="AI Report",
            page=3,
            chunk_index=0,
            score=0.92,
            snippet="RAG combines retrieval with generation.",
        )
    ]
    ctx = _build_context(sources)
    assert "From 'AI Report'" in ctx
    assert "(page 3)" in ctx
    assert "relevance: 0.92" in ctx
    assert "RAG combines retrieval" in ctx


def test_build_context_without_page():
    from app.services.rag_pipeline import _build_context
    from app.models.schemas import Source

    sources = [
        Source(
            document_id="doc-2",
            document_name="Manual",
            page=None,
            chunk_index=1,
            score=0.75,
            snippet="Step 1: configure settings.",
        )
    ]
    ctx = _build_context(sources)
    assert "(page" not in ctx
    assert "From 'Manual'" in ctx


def test_build_context_multiple_sources():
    from app.services.rag_pipeline import _build_context
    from app.models.schemas import Source

    sources = [
        Source(document_id=f"d{i}", document_name=f"Doc {i}",
               chunk_index=0, score=0.8, snippet=f"Snippet {i}")
        for i in range(3)
    ]
    ctx = _build_context(sources)
    assert "[1]" in ctx
    assert "[2]" in ctx
    assert "[3]" in ctx


# ─────────────────────────────────────────────────────────────
# RAGPipeline chat history helpers
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def pipeline_with_redis():
    from app.services.rag_pipeline import RAGPipeline
    p = RAGPipeline()
    p._redis = MagicMock()
    return p


def test_get_history_returns_empty_when_redis_returns_none(pipeline_with_redis):
    pipeline_with_redis._redis.get.return_value = None
    history = pipeline_with_redis._get_history("session-1")
    assert history == []


def test_get_history_parses_json(pipeline_with_redis):
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
    pipeline_with_redis._redis.get.return_value = json.dumps(messages)
    history = pipeline_with_redis._get_history("session-1")
    assert len(history) == 2
    assert history[0]["role"] == "user"


def test_get_history_returns_empty_on_error(pipeline_with_redis):
    pipeline_with_redis._redis.get.side_effect = Exception("Redis down")
    history = pipeline_with_redis._get_history("session-1")
    assert history == []


def test_save_history_calls_setex(pipeline_with_redis):
    from app.core.config import get_settings
    settings = get_settings()
    history = [{"role": "user", "content": "Test"}]
    pipeline_with_redis._save_history("session-2", history)
    pipeline_with_redis._redis.setex.assert_called_once_with(
        "chat_history:session-2",
        settings.chat_history_ttl,
        json.dumps(history),
    )
