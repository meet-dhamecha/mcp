"""
RAG Pipeline — retrieves context from Qdrant + generates answer via LLM.
Called from Celery workers (sync) or directly (async path).
"""

from typing import List, Optional
import json
import redis
from openai import OpenAI
from loguru import logger

from app.core.config import get_settings
from app.models.schemas import Source, AnswerPayload, TaskStatus
from app.services.vector_store import vector_store

settings = get_settings()

# ──────────────────────────────────────────────────────────────
# System prompt — tune this for your domain
# ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a friendly and helpful AI Knowledge Assistant. You can have natural conversations and also answer questions based on the provided document context.
Use the conversation history to maintain context and provide relevant follow-up responses.

Rules:
- For greetings and casual conversation, respond naturally and warmly.
- When document context is provided, answer concisely and accurately using that context.
- If document context is provided but doesn't contain enough information, say so honestly.
- When no document context is available, let the user know you can help them explore their documents.
- Do NOT make up information about documents.
- Cite which document/section your answer comes from when relevant.
- Keep answers under 300 words unless the question requires more detail.
- You can respond in the same language the user asks in (English, Urdu, Arabic, etc.).
"""

CONTEXT_WITH_DOCS = """
<document_context>
{context_blocks}
</document_context>

Question: {question}

Answer based on the document context above:"""

CONTEXT_WITHOUT_DOCS = """No relevant documents were found for this query.

User message: {question}

Respond naturally. If this is a greeting, respond warmly. If it's a question, let them know you couldn't find matching documents and suggest they try rephrasing or ask specific questions about their uploaded documents."""


def _build_context(sources: List[Source]) -> str:
    blocks = []
    for i, s in enumerate(sources, 1):
        page_info = f" (page {s.page})" if s.page else ""
        blocks.append(
            f"[{i}] From '{s.document_name}'{page_info} (relevance: {s.score:.2f}):\n{s.snippet}"
        )
    return "\n\n".join(blocks)


class RAGPipeline:
    def __init__(self):
        self._llm: Optional[OpenAI] = None
        self._redis = None

    def init(self):
        """Called during FastAPI lifespan startup."""
        self._ensure_initialized()
        logger.info("RAG pipeline (Gemini) ready ✅")

    def _ensure_initialized(self):
        """Lazy init for Celery workers that don't call init()."""
        if self._llm is None:
            api_key = settings.gemini_api_key or settings.openai_api_key
            self._llm = OpenAI(
                api_key=api_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
            )
        if self._redis is None:
            self._redis = redis.from_url(settings.redis_url, decode_responses=True)

    def _get_history(self, session_id: str) -> list:
        if not self._redis:
            return []
        try:
            raw = self._redis.get(f"chat_history:{session_id}")
            return json.loads(raw) if raw else []
        except Exception as e:
            logger.error(f"[RAG] Failed to get history: {e}")
            return []

    def _save_history(self, session_id: str, history: list):
        if not self._redis:
            return
        try:
            self._redis.setex(
                f"chat_history:{session_id}",
                settings.chat_history_ttl,   # configurable — not hardcoded
                json.dumps(history),
            )
        except Exception as e:
            logger.error(f"[RAG] Failed to save history: {e}")

    def run(
        self,
        session_id: str,
        question: str,
        metadata_filter: Optional[dict] = None,
        top_k: Optional[int] = None,
    ) -> tuple[str, List[Source]]:
        """
        Sync execution (for Celery workers).
        Returns (answer_text, sources).
        """
        self._ensure_initialized()

        # Step 1: Retrieve
        sources = vector_store.sync_search(
            query=question,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

        # Step 2: Build prompt (always call LLM, even without sources)
        if sources:
            context = _build_context(sources)
            prompt = CONTEXT_WITH_DOCS.format(
                context_blocks=context,
                question=question,
            )
        else:
            prompt = CONTEXT_WITHOUT_DOCS.format(question=question)

        # Step 3: Fetch Chat History
        history = self._get_history(session_id)
        
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        # Step 4: Generate
        logger.debug(f"[RAG] Calling LLM with {len(sources)} sources and {len(history)} history msgs")

        # Use gemini_model when Gemini API key is configured, else fall back to llm_model
        model_name = settings.gemini_model if settings.gemini_api_key else settings.llm_model

        response = self._llm.chat.completions.create(
            model=model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            messages=messages,
        )

        answer = response.choices[0].message.content.strip()

        # Save updated history (keep last N messages to bound context size)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        self._save_history(session_id, history[-settings.chat_history_max_messages:])

        return answer, sources

    def run_stream(
        self,
        session_id: str,
        question: str,
        metadata_filter=None,
        top_k=None,
    ):
        """
        Streaming execution — yields text chunks as they arrive from the LLM.
        Used by the Celery worker when request.stream=True.
        """
        self._ensure_initialized()

        sources = vector_store.sync_search(
            query=question,
            top_k=top_k,
            metadata_filter=metadata_filter,
        )

        # Build prompt (always call LLM, even without sources)
        if sources:
            context = _build_context(sources)
            prompt = CONTEXT_WITH_DOCS.format(context_blocks=context, question=question)
        else:
            prompt = CONTEXT_WITHOUT_DOCS.format(question=question)

        history = self._get_history(session_id)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        model_name = settings.gemini_model if settings.gemini_api_key else settings.llm_model

        stream = self._llm.chat.completions.create(
            model=model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            messages=messages,
            stream=True,
        )

        full_answer = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                full_answer += delta
                yield delta  # caller publishes this chunk to Redis pub/sub

        # Persist history after streaming completes
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": full_answer})
        self._save_history(session_id, history[-settings.chat_history_max_messages:])


        # Return sources as a final sentinel so caller can build AnswerPayload
        return sources


# Singleton
rag_pipeline = RAGPipeline()