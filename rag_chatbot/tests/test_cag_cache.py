"""
Unit tests for CAG cache utilities.
Tests the pure functions that don't need external services.
"""
import time
import json
import pytest
from unittest.mock import MagicMock, patch


# ─────────────────────────────────────────────────────────────
# _cosine — pure function, no mocks needed
# ─────────────────────────────────────────────────────────────

def test_cosine_identical_vectors():
    from app.services.cag_cache import _cosine
    v = [1.0, 0.0, 0.0]
    assert _cosine(v, v) == pytest.approx(1.0, abs=1e-6)


def test_cosine_orthogonal_vectors():
    from app.services.cag_cache import _cosine
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert _cosine(a, b) == pytest.approx(0.0, abs=1e-6)


def test_cosine_opposite_vectors():
    from app.services.cag_cache import _cosine
    a = [1.0, 0.0]
    b = [-1.0, 0.0]
    assert _cosine(a, b) == pytest.approx(-1.0, abs=1e-6)


def test_cosine_zero_vector_returns_zero():
    from app.services.cag_cache import _cosine
    assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_cosine_partial_similarity():
    from app.services.cag_cache import _cosine
    import math
    a = [1.0, 1.0]
    b = [1.0, 0.0]
    expected = 1.0 / math.sqrt(2)
    assert _cosine(a, b) == pytest.approx(expected, abs=1e-5)


# ─────────────────────────────────────────────────────────────
# CAGCache.get / CAGCache.set — mock Redis
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def cag_with_redis():
    """Return a CAGCache instance with a mocked Redis client."""
    from app.services.cag_cache import CAGCache
    cache = CAGCache()
    cache._redis = MagicMock()
    return cache


def test_cag_get_returns_none_when_index_empty(cag_with_redis):
    cag_with_redis._redis.zrevrange.return_value = []
    result = cag_with_redis.get([0.1, 0.2, 0.3])
    assert result is None


def test_cag_get_cache_hit(cag_with_redis):
    """A stored answer at similarity=1.0 should be returned on identical query."""
    from app.models.schemas import AnswerPayload, TaskStatus
    from datetime import datetime

    test_vec = [1.0, 0.0, 0.0]
    stored_payload = AnswerPayload(
        request_id="req-123",
        session_id="sess-abc",
        question="What is RAG?",
        answer="RAG stands for Retrieval Augmented Generation.",
        sources=[],
        status=TaskStatus.COMPLETED,
        latency_ms=200.0,
        timestamp=datetime.utcnow(),
    )

    key = "testkey"
    cag_with_redis._redis.zrevrange.return_value = [key]
    cag_with_redis._redis.get.side_effect = lambda k: (
        json.dumps(test_vec) if k == f"cag:vec:{key}" else stored_payload.model_dump_json()
    )

    result = cag_with_redis.get(test_vec)

    assert result is not None
    assert result.answer == stored_payload.answer
    assert result.from_cache is True


def test_cag_get_cache_miss_low_similarity(cag_with_redis):
    """Query vector orthogonal to stored vector should NOT return cached answer."""
    import json

    stored_vec = [1.0, 0.0]
    query_vec = [0.0, 1.0]
    key = "testkey"

    cag_with_redis._redis.zrevrange.return_value = [key]
    cag_with_redis._redis.get.side_effect = lambda k: (
        json.dumps(stored_vec) if k == f"cag:vec:{key}" else None
    )

    result = cag_with_redis.get(query_vec)
    assert result is None


def test_cag_set_calls_pipeline(cag_with_redis):
    """set() should write vec, ans and update the sorted index via pipeline."""
    from app.models.schemas import AnswerPayload, TaskStatus
    from datetime import datetime

    payload = AnswerPayload(
        request_id="req-set",
        session_id="sess-set",
        question="test?",
        answer="test answer",
        sources=[],
        status=TaskStatus.COMPLETED,
        latency_ms=50.0,
        timestamp=datetime.utcnow(),
    )
    vec = [0.5, 0.5]

    pipe_mock = MagicMock()
    cag_with_redis._redis.pipeline.return_value = pipe_mock

    cag_with_redis.set(vec, payload)

    pipe_mock.setex.assert_called()
    pipe_mock.zadd.assert_called_once()
    pipe_mock.expire.assert_called_once()
    pipe_mock.execute.assert_called_once()
