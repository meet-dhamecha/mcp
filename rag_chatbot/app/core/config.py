from pydantic_settings import BaseSettings
from pydantic import field_validator
from typing import List
from functools import lru_cache


class Settings(BaseSettings):
    # ── LLM ──────────────────────────────────────
    openai_api_key: str = ""
    gemini_api_key: str = ""
    # Single field for the LLM model name
    llm_model: str = "gpt-4o-mini"
    # Gemini-specific model (used when gemini_api_key is set)
    gemini_model: str = "gemini-2.5-flash"
    openai_embedding_model: str = "text-embedding-3-small"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    # ── Embeddings ───────────────────────────────
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384

    # ── Qdrant ───────────────────────────────────
    # Single URL is the source of truth; host/port are derived from it
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection_name: str = "documents_v2"

    # ── Redis / Celery ───────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"

    # ── CAG ──────────────────────────────────────
    # Single TTL field (seconds)
    cag_cache_ttl_seconds: int = 3600
    cag_similarity_threshold: float = 0.92
    cag_max_cached_items: int = 200

    # ── RAG ──────────────────────────────────────
    rag_top_k: int = 5
    rag_score_threshold: float = 0.25  # lower for multilingual cross-language matches
    chunk_size: int = 512
    chunk_overlap: int = 64
    # Snippet shown to user in source cards (characters)
    snippet_max_length: int = 300

    # ── Chat History ─────────────────────────────
    chat_history_ttl: int = 3600
    chat_history_max_messages: int = 10

    # ── WebSocket ────────────────────────────────
    ws_heartbeat_interval: int = 30
    ws_max_connections: int = 1000

    # ── CORS ─────────────────────────────────────
    # Comma-separated in .env, e.g. http://localhost,http://example.com
    cors_origins: str = "http://localhost,http://localhost:8000,http://127.0.0.1,http://127.0.0.1:8000"

    @property
    def cors_origins_list(self) -> List[str]:
        """Parse comma-separated CORS origins into a list."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    # ── Flower ───────────────────────────────────
    flower_user: str = "admin"
    flower_password: str = "changeme"

    # ── App ──────────────────────────────────────
    app_name: str = "RAG-CAG-Chatbot"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = False
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()