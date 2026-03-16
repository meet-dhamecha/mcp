"""
FastAPI Application — Entry Point
"""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from loguru import logger

from app.core.config import get_settings
from app.api.routes import router as api_router
from app.api.websocket import router as ws_router
from app.services.vector_store import vector_store
from app.services.cag_cache import cag_cache
from app.services.rag_pipeline import rag_pipeline

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup + shutdown lifecycle."""
    logger.info("🚀 Starting RAG+CAG chatbot server...")

    # Initialise services
    await vector_store.init()
    cag_cache.init()
    rag_pipeline.init()

    logger.info("✅ All services ready. Server is live.")
    yield

    # ── Graceful shutdown ──────────────────────────────────
    logger.info("👋 Shutting down — closing connections...")
    try:
        if vector_store._client:
            await vector_store._client.close()
        if vector_store._sync_client:
            vector_store._sync_client.close()
        logger.info("Qdrant connections closed.")
    except Exception as e:
        logger.warning(f"Error closing Qdrant: {e}")

    try:
        if rag_pipeline._redis:
            rag_pipeline._redis.close()
        logger.info("Redis connection closed.")
    except Exception as e:
        logger.warning(f"Error closing Redis: {e}")

    logger.info("Shutdown complete.")


app = FastAPI(
    title="RAG + CAG Chatbot API",
    description="""
## Real-time Document Q&A via RAG + CAG

**Architecture:**
- 🔍 **RAG** (Retrieval Augmented Generation) — Qdrant similarity search + LLM
- ⚡ **CAG** (Cache Augmented Generation) — Redis semantic answer cache
- 🔄 **Celery** — async background processing, never blocks the API
- 🌐 **WebSocket Hub** — real-time answer delivery by session_id
- 📨 **Request ID** — submit question → get ID → receive answer via WS

**Flow:**
```
Client POST /api/ask  →  request_id returned immediately
         ↓
     Celery task (CAG check → Qdrant RAG → LLM → cache)
         ↓
     Redis pub/sub channel
         ↓
     WebSocket /ws/{session_id}  →  Client receives answer
```
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — origins are read from CORS_ORIGINS env var (comma-separated list)
# Wildcard + credentials is rejected by browsers; use explicit origins instead.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(api_router)
app.include_router(ws_router)

# ── Serve frontend static files ────────────────────────────
# This lets the frontend + API share the same origin (port 8000)
# so dynamic URLs like window.location.origin just work.
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
logger.info(f"Frontend directory: {FRONTEND_DIR} (exists={FRONTEND_DIR.is_dir()})")

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")


@app.get("/")
async def root():
    """Serve the chatbot frontend at the root URL."""
    index = FRONTEND_DIR / "index.html"
    logger.debug(f"Serving index.html from: {index} (exists={index.exists()})")
    if index.exists():
        return FileResponse(str(index), media_type="text/html")
    return {
        "service": "RAG+CAG Chatbot",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }