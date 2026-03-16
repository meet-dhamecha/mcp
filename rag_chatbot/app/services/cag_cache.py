"""
CAG — Cache Augmented Generation
─────────────────────────────────
Strategy: before hitting the LLM, check if a semantically-similar
question was already answered. If yes → return cached answer instantly.

Cache key = embedding of question, stored in Redis as a sorted set
scored by recency + matched via cosine similarity in a small linear scan
(fast because the hot-question space is bounded in practice).

Flow:
  1. Embed incoming question
  2. Scan recent cache entries (last N) and compute cosine sim
  3. If max_sim >= threshold → return cached AnswerPayload
  4. After LLM answers → store in cache
"""

import json
import time
import hashlib
import numpy as np
import redis
from typing import Optional, List, Tuple
from loguru import logger

from app.core.config import get_settings
from app.models.schemas import AnswerPayload, TaskStatus

settings = get_settings()

# Maximum cached entries to scan for similarity
_MAX_SCAN = 200


def _cosine(a: List[float], b: List[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


class CAGCache:
    def __init__(self):
        self._redis: Optional[redis.Redis] = None

    def init(self):
        """Called during FastAPI lifespan startup."""
        self._ensure_initialized()
        logger.info("CAG cache connected to Redis ✅")

    def _ensure_initialized(self):
        """Lazy init for Celery workers that don't call init()."""
        if self._redis is None:
            self._redis = redis.from_url(settings.redis_url, decode_responses=True)

    # ─────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────

    def get(self, question_embedding: List[float]) -> Optional[AnswerPayload]:
        """Return cached answer if semantically similar question exists."""
        self._ensure_initialized()

        # Get recent cache keys (sorted set: score=timestamp)
        keys = self._redis.zrevrange("cag:index", 0, _MAX_SCAN - 1)
        if not keys:
            return None

        best_sim, best_key = 0.0, None
        for key in keys:
            raw = self._redis.get(f"cag:vec:{key}")
            if not raw:
                continue
            cached_vec = json.loads(raw)
            sim = _cosine(question_embedding, cached_vec)
            if sim > best_sim:
                best_sim, best_key = sim, key

        if best_sim >= settings.cag_similarity_threshold and best_key:
            raw_answer = self._redis.get(f"cag:ans:{best_key}")
            if raw_answer:
                logger.info(f"[CAG] Cache HIT  sim={best_sim:.3f}  key={best_key[:16]}…")
                payload = AnswerPayload.model_validate_json(raw_answer)
                payload.from_cache = True
                payload.status = TaskStatus.CACHED
                return payload

        return None

    def set(self, question_embedding: List[float], answer: AnswerPayload):
        """Store answer in CAG cache."""
        if not self._redis:
            return

        key = hashlib.sha256(
            json.dumps(question_embedding[:8]).encode()  # short fingerprint
            + str(time.time_ns()).encode()
        ).hexdigest()[:32]

        ttl = settings.cag_cache_ttl_seconds
        pipe = self._redis.pipeline()
        pipe.setex(f"cag:vec:{key}", ttl, json.dumps(question_embedding))
        pipe.setex(f"cag:ans:{key}", ttl, answer.model_dump_json())
        pipe.zadd("cag:index", {key: time.time()})
        # Give the index itself a rolling TTL so stale keys are auto-removed.
        # We use 2× the individual entry TTL as a safe buffer.
        pipe.expire("cag:index", ttl * 2)
        # trim index to _MAX_SCAN entries, keeping the most recent
        pipe.zremrangebyrank("cag:index", 0, -((_MAX_SCAN * 2) + 1))
        pipe.execute()

        logger.info(f"[CAG] Cached answer key={key[:16]}… ttl={ttl}s")


# Singleton
cag_cache = CAGCache()