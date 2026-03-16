"""
REST API routes
───────────────
POST /api/ask                     → submit question, get request_id back immediately
GET  /api/status/:id              → poll task status (fallback if WS unavailable)
POST /api/documents/upload        → upload + index a document (Phase 6.1)
DELETE /api/session/:session_id   → clear chat history (Phase 6.4)
GET  /api/health                  → health check
GET  /api/stats                   → hub stats
"""

import uuid
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks
from celery.result import AsyncResult
from loguru import logger
import redis

from app.models.schemas import (
    QuestionRequest, QuestionResponse, TaskStatus,
    TaskStatusResponse, AnswerPayload, DocumentUploadResponse,
)
from app.services.ws_hub import hub
from app.tasks.worker import celery_app, process_question, ingest_document_task
from app.core.config import get_settings

router = APIRouter(prefix="/api", tags=["RAG Chat"])
settings = get_settings()

# Supported upload file types
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}


@router.post("/ask", response_model=QuestionResponse, status_code=202)
async def ask_question(request: QuestionRequest):
    """
    Submit a question. Returns request_id immediately.
    The answer is delivered via WebSocket when ready.
    Clients that can't use WebSocket may poll GET /api/status/{request_id}.
    Set stream=true in the body for token-by-token streaming via WebSocket.
    """
    request_id = str(uuid.uuid4())

    # Dispatch Celery task
    process_question.apply_async(
        kwargs={
            "request_id": request_id,
            "session_id": request.session_id,
            "question": request.question,
            "metadata_filter": request.metadata_filter,
            "top_k": request.top_k,
            "stream": request.stream,
        },
        task_id=request_id,      # use request_id as celery task id for easy lookup
        queue="questions",
    )

    # Register in WS hub for routing
    await hub.register_request(request_id, request.session_id)

    logger.info(f"[API] Queued request_id={request_id}  session={request.session_id}  stream={request.stream}")
    return QuestionResponse(
        request_id=request_id,
        session_id=request.session_id,
        status=TaskStatus.PENDING,
    )


@router.get("/status/{request_id}", response_model=TaskStatusResponse)
async def get_status(request_id: str):
    """
    Poll-based fallback.  Returns current task status + result if done.
    Prefer WebSocket for real-time delivery.
    """
    result = AsyncResult(request_id, app=celery_app)

    if result.state == "PENDING":
        return TaskStatusResponse(request_id=request_id, status=TaskStatus.PENDING)

    if result.state == "STARTED":
        return TaskStatusResponse(request_id=request_id, status=TaskStatus.PROCESSING)

    if result.state == "SUCCESS":
        data = result.result
        if isinstance(data, dict):
            return TaskStatusResponse(
                request_id=request_id,
                status=TaskStatus.COMPLETED,
                result=AnswerPayload.model_validate(data),
            )

    if result.state == "FAILURE":
        return TaskStatusResponse(
            request_id=request_id,
            status=TaskStatus.FAILED,
            error=str(result.result),
        )

    return TaskStatusResponse(request_id=request_id, status=TaskStatus.PROCESSING)


# ─────────────────────────────────────────────
# Phase 6.1 — Document Upload Endpoint
# ─────────────────────────────────────────────

@router.post("/documents/upload", response_model=DocumentUploadResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF, TXT, DOCX, or MD file"),
    category: str = Form(default="general", description="Metadata category for filtering"),
):
    """
    Upload and index a document. The file is saved and ingestion runs
    as a Celery background task so the API returns immediately.
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Save to a temp directory that persists until the Celery task completes
    tmp_dir = tempfile.mkdtemp(prefix="rag_upload_")
    dest_path = os.path.join(tmp_dir, file.filename)
    try:
        content = await file.read()
        with open(dest_path, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, dest_path))

    # Dispatch Celery ingestion task
    ingest_document_task.apply_async(
        kwargs={
            "file_path": dest_path,
            "document_name": file.filename,
            "document_id": document_id,
            "category": category,
        },
        queue="questions",
    )

    logger.info(f"[API] Upload queued: {file.filename} → document_id={document_id}")
    return DocumentUploadResponse(
        document_id=document_id,
        document_name=file.filename,
        chunk_count=0,    # actual count available after Celery task completes
        status="indexing",
        message=f"'{file.filename}' is being indexed in the background. Check /api/health for status.",
    )


# ─────────────────────────────────────────────
# Phase 6.4 — Session / Chat History Management
# ─────────────────────────────────────────────

@router.delete("/session/{session_id}", status_code=200)
async def clear_session(session_id: str):
    """
    Delete the conversation history for a given session.
    Call this from the frontend 'Clear Chat' button.
    """
    try:
        r = redis.from_url(settings.redis_url, decode_responses=True)
        deleted = r.delete(f"chat_history:{session_id}")
        r.close()
        logger.info(f"[API] Cleared history session={session_id}  deleted={deleted}")
        return {"session_id": session_id, "cleared": True, "keys_deleted": deleted}
    except Exception as e:
        logger.error(f"[API] Failed to clear session {session_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear session: {e}")


@router.get("/health")
async def health():
    return {"status": "ok", "hub": hub.stats}


@router.get("/stats")
async def stats():
    return hub.stats