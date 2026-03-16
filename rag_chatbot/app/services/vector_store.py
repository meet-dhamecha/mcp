"""
Qdrant Vector Store — handles similarity search for RAG.
Uses sentence-transformers for local embedding (fast + free).
"""

from typing import List, Optional, Dict, Any
from functools import lru_cache
import asyncio

from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue,
    SearchRequest, ScoredPoint,
)
from sentence_transformers import SentenceTransformer
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.models.schemas import Source

settings = get_settings()


class VectorStore:
    """
    Async Qdrant wrapper.
    Why Qdrant over ChromaDB?
      ✅ Native async client
      ✅ Payload filtering (filter by doc category, date, etc.)
      ✅ HNSW index with quantization → faster searches
      ✅ Horizontal scaling (Qdrant Cloud / self-hosted cluster)
      ✅ No GIL issues in concurrent workloads
    """

    def __init__(self):
        self._client: Optional[AsyncQdrantClient] = None
        self._sync_client: Optional[QdrantClient] = None
        self._embedder: Optional[SentenceTransformer] = None

    # ─────────────────────────────────────────────
    # Initialisation
    # ─────────────────────────────────────────────

    async def init(self):
        logger.info("Initialising Qdrant client...")
        self._client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=10,
        )
        # sync client is used by Celery workers (different event loop)
        self._sync_client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=10,
        )
        self._embedder = SentenceTransformer(settings.embedding_model)
        await self._ensure_collection()
        logger.info("Qdrant ready ✅")

    async def _ensure_collection(self):
        collections = await self._client.get_collections()
        names = [c.name for c in collections.collections]
        if settings.qdrant_collection_name not in names:
            await self._client.create_collection(
                collection_name=settings.qdrant_collection_name,
                vectors_config=VectorParams(
                    size=settings.embedding_dimension,
                    distance=Distance.COSINE,
                    on_disk=True,           # keep vectors on disk for large corpora
                ),
            )
            logger.info(f"Created collection: {settings.qdrant_collection_name}")

    # ─────────────────────────────────────────────
    # Embedding
    # ─────────────────────────────────────────────

    def _ensure_initialized(self):
        """Lazy sync init for Celery workers that don't call async init()."""
        if self._embedder is None:
            logger.info("Lazy-initialising embedder + sync Qdrant client (worker context)...")
            self._embedder = SentenceTransformer(settings.embedding_model)
        if self._sync_client is None:
            self._sync_client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                timeout=10,
            )

    def embed(self, text: str) -> List[float]:
        """Sync embed (used by Celery workers)."""
        self._ensure_initialized()
        return self._embedder.encode(
            text,
            normalize_embeddings=True,  # cosine similarity ≡ dot product
            batch_size=1,
        ).tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        self._ensure_initialized()
        return self._embedder.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        ).tolist()

    # ─────────────────────────────────────────────
    # Async search (used by API / WS layer)
    # ─────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.1, max=1))
    async def async_search(
        self,
        query: str,
        top_k: int = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Source]:
        top_k = top_k or settings.rag_top_k

        # ⚠️  SentenceTransformer.encode is CPU-bound + blocking.
        # Running it directly in an async function would freeze the entire event loop.
        # We offload it to a thread pool so other coroutines keep running.
        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(None, self.embed, query)

        # Build optional payload filter
        qdrant_filter = None
        if metadata_filter:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in metadata_filter.items()
            ]
            qdrant_filter = Filter(must=conditions)

        results: List[ScoredPoint] = await self._client.search(
            collection_name=settings.qdrant_collection_name,
            query_vector=vector,
            limit=top_k,
            score_threshold=settings.rag_score_threshold,
            query_filter=qdrant_filter,
            with_payload=True,
        )

        return [self._to_source(r) for r in results]

    # ─────────────────────────────────────────────
    # Sync search (used by Celery workers)
    # ─────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.1, max=1))
    def sync_search(
        self,
        query: str,
        top_k: int = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Source]:
        top_k = top_k or settings.rag_top_k
        vector = self.embed(query)

        qdrant_filter = None
        if metadata_filter:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in metadata_filter.items()
            ]
            qdrant_filter = Filter(must=conditions)

        results = self._sync_client.search(
            collection_name=settings.qdrant_collection_name,
            query_vector=vector,
            limit=top_k,
            score_threshold=settings.rag_score_threshold,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        return [self._to_source(r) for r in results]

    def _to_source(self, point: ScoredPoint) -> Source:
        p = point.payload or {}
        return Source(
            document_id=str(p.get("document_id", "")),
            document_name=p.get("document_name", "Unknown"),
            page=p.get("page"),
            chunk_index=p.get("chunk_index", 0),
            score=round(point.score, 4),
            # Use configurable length so it can be tuned without touching code
            snippet=p.get("text", "")[:settings.snippet_max_length],
        )

    # ─────────────────────────────────────────────
    # Indexing (run once via scripts/ingest.py)
    # ─────────────────────────────────────────────

    async def upsert_chunks(self, chunks: List[Dict[str, Any]]):
        """
        chunks = [{
            "id": "uuid",
            "text": "...",
            "document_id": "...",
            "document_name": "...",
            "page": 1,
            "chunk_index": 0,
            "category": "finance",   # any metadata for filtering
        }]
        """
        texts = [c["text"] for c in chunks]
        vectors = self.embed_batch(texts)

        points = [
            PointStruct(
                id=chunk["id"],
                vector=vec,
                payload={k: v for k, v in chunk.items() if k != "id"},
            )
            for chunk, vec in zip(chunks, vectors)
        ]

        await self._client.upsert(
            collection_name=settings.qdrant_collection_name,
            points=points,
            wait=True,
        )
        logger.info(f"Upserted {len(points)} chunks")


# Singleton
vector_store = VectorStore()