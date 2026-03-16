"""
Celery App + Tasks
──────────────────
The heavy lifting (embedding + retrieval + LLM call) runs here,
completely off the FastAPI event loop so WebSocket connections never block.

After the task finishes it pushes the answer to Redis pub/sub channel
"answers:<session_id>" which the FastAPI WS listener picks up and
forwards to the client in real-time.
"""

import time
import json
import uuid
from datetime import datetime

import redis
from celery import Celery
from loguru import logger

from app.core.config import get_settings
from app.models.schemas import AnswerPayload, TaskStatus, Source

settings = get_settings()

# ─────────────────────────────────────────────────────────────
# Celery application
# ─────────────────────────────────────────────────────────────
celery_app = Celery(
    "rag_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Speed optimisations
    task_acks_late=True,            # re-queue on worker crash
    worker_prefetch_multiplier=1,   # fair dispatch — don't hog tasks
    task_compression="gzip",
    result_compression="gzip",
    result_expires=3600,
    # Routing — separate queues for priority
    task_routes={
        "app.tasks.worker.process_question": {"queue": "questions"},
        "app.tasks.worker.ingest_document_task": {"queue": "questions"},
    },
)

# ─────────────────────────────────────────────────────────────
# Redis pub/sub (for pushing answers back to FastAPI)
# ─────────────────────────────────────────────────────────────
_redis_client = redis.from_url(settings.redis_url, decode_responses=True)


def _publish_answer(session_id: str, payload: AnswerPayload):
    """Publish finished answer to Redis channel so FastAPI WS layer picks it up."""
    channel = f"answers:{session_id}"
    _redis_client.publish(channel, payload.model_dump_json())


def _publish_stream_chunk(session_id: str, request_id: str, chunk: str):
    """Publish a streaming text chunk to Redis so the WS layer forwards it."""
    channel = f"answers:{session_id}"
    msg = json.dumps({"type": "stream_chunk", "request_id": request_id, "chunk": chunk})
    _redis_client.publish(channel, msg)


def _publish_stream_end(session_id: str, payload: AnswerPayload):
    """Publish the stream-end sentinel with full AnswerPayload."""
    channel = f"answers:{session_id}"
    msg_dict = {"type": "stream_end", "request_id": payload.request_id}
    msg_dict["payload"] = json.loads(payload.model_dump_json())
    _redis_client.publish(channel, json.dumps(msg_dict))


# ─────────────────────────────────────────────────────────────
# Main Celery task
# ─────────────────────────────────────────────────────────────
@celery_app.task(
    name="app.tasks.worker.process_question",
    bind=True,
    max_retries=2,
    default_retry_delay=1,
    soft_time_limit=60,     # LLM must respond in 60s (streaming may take longer)
    time_limit=70,
)
def process_question(
    self,
    request_id: str,
    session_id: str,
    question: str,
    metadata_filter: dict | None = None,
    top_k: int | None = None,
    stream: bool = False,
):
    """
    Full RAG pipeline executed in Celery worker.

    Steps:
      1. Check CAG cache (embedding similarity)
      2. If miss → Qdrant retrieval + LLM (supports streaming)
      3. Store result in CAG cache
      4. Publish answer to Redis channel

    Fix: Errors are only published to the client AFTER all retries
    are exhausted. On intermediate failures, a "retrying" status is
    sent instead so the client stays informed without receiving a
    premature error.
    """
    t0 = time.perf_counter()
    logger.info(f"[Task] START request_id={request_id} stream={stream}")

    try:
        # Lazy imports inside task to avoid circular deps at startup
        from app.services.cag_cache import cag_cache
        from app.services.vector_store import vector_store
        from app.services.rag_pipeline import rag_pipeline

        # ── 1. Embed question (shared for CAG + retrieval) ──
        question_vec = vector_store.embed(question)

        # ── 2. CAG cache check ──
        cached = cag_cache.get(question_vec)
        if cached:
            cached.request_id = request_id
            cached.session_id = session_id
            cached.latency_ms = (time.perf_counter() - t0) * 1000
            _publish_answer(session_id, cached)
            logger.info(f"[Task] CAG HIT  latency={cached.latency_ms:.0f}ms")
            return cached.model_dump(mode="json")

        # ── 3a. Streaming path ──
        if stream:
            sources = []
            full_answer = ""
            try:
                for item in rag_pipeline.run_stream(
                    session_id=session_id,
                    question=question,
                    metadata_filter=metadata_filter,
                    top_k=top_k,
                ):
                    if isinstance(item, str):
                        full_answer += item
                        _publish_stream_chunk(session_id, request_id, item)
                    elif isinstance(item, list):
                        sources = item     # run_stream returns sources at the end
            except StopIteration as e:
                if e.value:
                    sources = e.value

            latency_ms = (time.perf_counter() - t0) * 1000
            payload = AnswerPayload(
                request_id=request_id,
                session_id=session_id,
                question=question,
                answer=full_answer,
                sources=sources,
                status=TaskStatus.COMPLETED,
                latency_ms=latency_ms,
                from_cache=False,
                timestamp=datetime.utcnow(),
            )
            cag_cache.set(question_vec, payload)
            _publish_stream_end(session_id, payload)
            logger.info(f"[Task] STREAM DONE  latency={latency_ms:.0f}ms  request_id={request_id}")
            return payload.model_dump(mode="json")

        # ── 3b. Normal (non-streaming) path ──
        answer_text, sources = rag_pipeline.run(
            session_id=session_id,
            question=question,
            metadata_filter=metadata_filter,
            top_k=top_k,
        )

        latency_ms = (time.perf_counter() - t0) * 1000

        payload = AnswerPayload(
            request_id=request_id,
            session_id=session_id,
            question=question,
            answer=answer_text,
            sources=sources,
            status=TaskStatus.COMPLETED,
            latency_ms=latency_ms,
            from_cache=False,
            timestamp=datetime.utcnow(),
        )

        # ── 4. Store in CAG cache ──
        cag_cache.set(question_vec, payload)

        # ── 5. Publish to Redis → FastAPI WS ──
        _publish_answer(session_id, payload)
        logger.info(f"[Task] DONE  latency={latency_ms:.0f}ms  request_id={request_id}")

        return payload.model_dump(mode="json")

    except Exception as exc:
        logger.exception(f"[Task] FAILED (attempt {self.request.retries + 1}) request_id={request_id}: {exc}")

        is_final_attempt = self.request.retries >= self.max_retries

        if is_final_attempt:
            # All retries exhausted → tell the client it failed
            error_payload = AnswerPayload(
                request_id=request_id,
                session_id=session_id,
                question=question,
                answer=f"An error occurred after {self.max_retries + 1} attempts: {str(exc)}",
                sources=[],
                status=TaskStatus.FAILED,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
            _publish_answer(session_id, error_payload)
            # Don't retry — just re-raise so Celery marks it FAILURE
            raise exc
        else:
            # Publish a retrying status so the client knows we're still working
            retrying_msg = json.dumps({
                "type": "status",
                "request_id": request_id,
                "payload": {"status": "retrying", "attempt": self.request.retries + 2},
            })
            _redis_client.publish(f"answers:{session_id}", retrying_msg)
            raise self.retry(exc=exc)


# ─────────────────────────────────────────────────────────────
# Document ingestion task (for upload endpoint)
# ─────────────────────────────────────────────────────────────
@celery_app.task(
    name="app.tasks.worker.ingest_document_task",
    bind=True,
    max_retries=1,
    soft_time_limit=300,
    time_limit=360,
)
def ingest_document_task(
    self,
    file_path: str,
    document_name: str,
    document_id: str,
    category: str = "general",
):
    """
    Background Celery task for document ingestion.
    Called by the /api/documents/upload endpoint.
    """
    import asyncio
    from pathlib import Path
    from langchain_community.document_loaders import (
        PyPDFLoader, TextLoader, Docx2txtLoader, UnstructuredMarkdownLoader,
    )
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from app.services.vector_store import vector_store
    import uuid as _uuid

    logger.info(f"[Ingest] START file={document_name}")

    try:
        path = Path(file_path)
        ext = path.suffix.lower()
        loaders = {
            ".pdf": PyPDFLoader, ".txt": TextLoader,
            ".docx": Docx2txtLoader, ".md": UnstructuredMarkdownLoader,
        }
        loader_cls = loaders.get(ext)
        if not loader_cls:
            raise ValueError(f"Unsupported file type: {ext}")

        docs = loader_cls(str(path)).load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks_raw = splitter.split_documents(docs)
        chunks = [
            {
                "id": str(_uuid.uuid4()),
                "text": c.page_content.strip(),
                "document_id": document_id,
                "document_name": document_name,
                "page": c.metadata.get("page"),
                "chunk_index": i,
                "category": category,
            }
            for i, c in enumerate(chunks_raw)
        ]

        if not chunks:
            logger.warning(f"[Ingest] No chunks for {document_name}")
            return {"chunk_count": 0}

        # Upsert in batches of 50
        batch_size = 50
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            for i in range(0, len(chunks), batch_size):
                loop.run_until_complete(vector_store.upsert_chunks(chunks[i:i + batch_size]))
        finally:
            loop.close()

        logger.success(f"[Ingest] DONE  {document_name} → {len(chunks)} chunks")
        return {"chunk_count": len(chunks)}

    except Exception as exc:
        logger.exception(f"[Ingest] FAILED file={document_name}: {exc}")
        raise self.retry(exc=exc)