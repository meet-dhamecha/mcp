"""
Integration tests for REST API endpoints.
Uses FastAPI's TestClient with mocked Celery and Redis so no real services needed.
"""
import uuid
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient


# ─────────────────────────────────────────────────────────────
# App fixture — patch heavy startup services before import
# ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """
    Create a TestClient with all external services mocked:
      - vector_store.init()    → no Qdrant connection
      - cag_cache.init()       → no Redis connection
      - rag_pipeline.init()    → no OpenAI / Gemini connection
    """
    with (
        patch("app.services.vector_store.VectorStore.init", new_callable=AsyncMock),
        patch("app.services.vector_store.VectorStore._ensure_collection", new_callable=AsyncMock),
        patch("app.services.cag_cache.CAGCache.init"),
        patch("app.services.rag_pipeline.RAGPipeline.init"),
    ):
        from app.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


# ─────────────────────────────────────────────────────────────
# GET /api/health
# ─────────────────────────────────────────────────────────────

def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


# ─────────────────────────────────────────────────────────────
# GET /
# ─────────────────────────────────────────────────────────────

def test_root_endpoint(client):
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert "service" in data


# ─────────────────────────────────────────────────────────────
# POST /api/ask
# ─────────────────────────────────────────────────────────────

def test_ask_returns_202_with_request_id(client):
    mock_result = MagicMock()
    mock_result.id = str(uuid.uuid4())

    with (
        patch("app.api.routes.process_question") as mock_task,
        patch("app.services.ws_hub.hub.register_request", new_callable=AsyncMock),
    ):
        mock_task.apply_async.return_value = mock_result

        resp = client.post("/api/ask", json={
            "question": "What is retrieval augmented generation?",
            "session_id": str(uuid.uuid4()),
        })

    assert resp.status_code == 202
    data = resp.json()
    assert "request_id" in data
    assert "session_id" in data
    assert data["status"] == "pending"


def test_ask_rejects_empty_question(client):
    resp = client.post("/api/ask", json={
        "question": "ab",   # below min_length=3
        "session_id": str(uuid.uuid4()),
    })
    assert resp.status_code == 422


def test_ask_rejects_question_too_long(client):
    resp = client.post("/api/ask", json={
        "question": "x" * 2001,  # above max_length=2000
        "session_id": str(uuid.uuid4()),
    })
    assert resp.status_code == 422


def test_ask_auto_generates_session_id(client):
    """When no session_id is provided, the schema auto-generates a UUID."""
    mock_result = MagicMock()
    mock_result.id = str(uuid.uuid4())

    with (
        patch("app.api.routes.process_question") as mock_task,
        patch("app.services.ws_hub.hub.register_request", new_callable=AsyncMock),
    ):
        mock_task.apply_async.return_value = mock_result

        resp = client.post("/api/ask", json={
            "question": "Tell me about CAG caching",
        })

    assert resp.status_code == 202
    data = resp.json()
    assert "session_id" in data
    # should be a valid UUID
    uuid.UUID(data["session_id"])


# ─────────────────────────────────────────────────────────────
# DELETE /api/session/{session_id}
# ─────────────────────────────────────────────────────────────

def test_clear_session_returns_200(client):
    fake_session = str(uuid.uuid4())
    with patch("app.api.routes.redis") as mock_redis_module:
        mock_conn = MagicMock()
        mock_redis_module.from_url.return_value = mock_conn
        mock_conn.delete.return_value = 1

        resp = client.delete(f"/api/session/{fake_session}")

    assert resp.status_code == 200
    data = resp.json()
    assert data["cleared"] is True
    assert data["session_id"] == fake_session


# ─────────────────────────────────────────────────────────────
# POST /api/documents/upload
# ─────────────────────────────────────────────────────────────

def test_upload_rejects_unsupported_file_type(client):
    """Files with extensions outside .pdf/.txt/.docx/.md should be rejected."""
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("test.exe", b"MZ\x90\x00", "application/octet-stream")},
        data={"category": "general"},
    )
    assert resp.status_code == 415


def test_upload_accepts_txt_file(client):
    with patch("app.api.routes.ingest_document_task") as mock_task:
        mock_task.apply_async.return_value = MagicMock()

        resp = client.post(
            "/api/documents/upload",
            files={"file": ("readme.txt", b"Hello world", "text/plain")},
            data={"category": "docs"},
        )

    assert resp.status_code == 202
    data = resp.json()
    assert data["document_name"] == "readme.txt"
    assert data["status"] == "indexing"


# ─────────────────────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────────────────────

def test_question_response_includes_session_id():
    """QuestionResponse must have session_id field (fixes issue 3.4)."""
    from app.models.schemas import QuestionResponse, TaskStatus
    resp = QuestionResponse(
        request_id="r1",
        session_id="s1",
        status=TaskStatus.PENDING,
    )
    assert resp.session_id == "s1"


def test_answer_payload_has_all_fields():
    from app.models.schemas import AnswerPayload, TaskStatus, Source
    from datetime import datetime

    payload = AnswerPayload(
        request_id="r1",
        session_id="s1",
        question="q?",
        answer="a.",
        sources=[
            Source(document_id="d1", document_name="Doc", chunk_index=0,
                   score=0.9, snippet="snip")
        ],
        status=TaskStatus.COMPLETED,
        latency_ms=100.0,
        from_cache=False,
        timestamp=datetime.utcnow(),
    )
    assert payload.sources[0].score == 0.9
    assert payload.from_cache is False
