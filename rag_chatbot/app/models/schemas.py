from pydantic import BaseModel, Field
from typing import Optional, List, Any
from enum import Enum
import uuid
from datetime import datetime


class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CACHED = "cached"          # answered from CAG cache (fastest)


class Source(BaseModel):
    document_id: str
    document_name: str
    page: Optional[int] = None
    chunk_index: int
    score: float
    snippet: str               # short excerpt shown to user


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))
    metadata_filter: Optional[dict] = None   # e.g. {"category": "finance"}
    top_k: Optional[int] = None              # override default RAG top_k
    stream: bool = False                      # enable token streaming via WebSocket


class QuestionResponse(BaseModel):
    request_id: str
    session_id: str                           # echoed back so client can confirm routing
    status: TaskStatus
    message: str = "Question queued for processing"


class DocumentUploadResponse(BaseModel):
    document_id: str
    document_name: str
    chunk_count: int
    status: str = "indexed"
    message: str = "Document successfully indexed"


class AnswerPayload(BaseModel):
    request_id: str
    session_id: str
    question: str
    answer: str
    sources: List[Source]
    status: TaskStatus
    latency_ms: float
    from_cache: bool = False
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class WebSocketMessage(BaseModel):
    type: str                   # "answer" | "error" | "status" | "ping"
    request_id: Optional[str] = None
    payload: Optional[Any] = None


class ErrorPayload(BaseModel):
    request_id: str
    error: str
    detail: Optional[str] = None


class TaskStatusResponse(BaseModel):
    request_id: str
    status: TaskStatus
    result: Optional[AnswerPayload] = None
    error: Optional[str] = None