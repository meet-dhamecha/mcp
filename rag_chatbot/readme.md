# 🤖 RAG + CAG Chatbot — FastAPI + WebSocket + Celery + Qdrant

Real-time document Q&A with **sub-second cached responses** and async background processing.

---

## 🏗️ Architecture

```
┌─────────────┐    POST /api/ask     ┌──────────────┐
│   Client    │ ──────────────────► │   FastAPI     │
│  (Browser)  │ ◄─── request_id ─── │   (Uvicorn)   │
│             │                      └──────┬────────┘
│  WebSocket  │                             │ enqueue
│  /ws/{sid}  │                      ┌──────▼────────┐
│             │ ◄── answer via WS ── │ Redis Pub/Sub │
│             │                      └──────▲────────┘
└─────────────┘                             │ publish
                                     ┌──────┴────────┐
                                     │ Celery Worker │
                                     │  1. CAG check │  ← Redis cache
                                     │  2. Qdrant RAG│  ← Vector search
                                     │  3. LLM call  │  ← OpenAI
                                     │  4. Cache set │
                                     └───────────────┘
```

### Why this design is fast:

| Layer | Technique | Speed |
|-------|-----------|-------|
| **CAG** | Semantic cache — reuse answers for similar questions | ~5ms |
| **Qdrant** | HNSW index, quantization, async client | ~20-50ms |
| **Celery** | Gevent pool — 20 concurrent workers per process | parallel |
| **WS** | Push delivery — no polling delay | instant |
| **LLM** | gpt-4o-mini — fastest quality model | ~500-1500ms |

---

## 🗂️ Project Structure

```
rag_chatbot/
├── app/
│   ├── main.py                  # FastAPI app + lifespan
│   ├── api/
│   │   ├── routes.py            # REST endpoints
│   │   └── websocket.py        # WS endpoint + Redis listener
│   ├── core/
│   │   └── config.py           # Settings (pydantic-settings)
│   ├── models/
│   │   └── schemas.py          # Pydantic models
│   ├── services/
│   │   ├── ws_hub.py           # WebSocket connection hub
│   │   ├── vector_store.py     # Qdrant wrapper
│   │   ├── cag_cache.py        # CAG semantic cache (Redis)
│   │   └── rag_pipeline.py     # RAG: retrieve + generate
│   └── tasks/
│       └── worker.py           # Celery tasks
├── scripts/
│   ├── ingest.py               # Document ingestion (run once)
│   └── client_example.js       # Browser client
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## ⚡ Quick Start

### 1. Clone and configure
```bash
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY
```

### 2. Start all services
```bash
docker compose up -d
```

### 3. Ingest your documents
```bash
# Put your PDFs/TXT/DOCX files in ./documents/
mkdir documents && cp your-docs/*.pdf documents/

docker compose exec api python scripts/ingest.py \
  --docs-dir ./documents \
  --category general
```

### 4. Test it
```bash
# Submit a question
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?", "session_id": "test-123"}'

# Response: {"request_id": "uuid", "status": "pending", ...}

# Poll status (WS is preferred)
curl http://localhost:8000/api/status/{request_id}
```

### 5. Connect via WebSocket
```javascript
// See scripts/client_example.js for full example
const ws = new WebSocket("ws://localhost:8000/ws/my-session-id");
ws.onmessage = (e) => console.log(JSON.parse(e.data));
```

---

## 🔌 API Reference

### POST `/api/ask`
Submit a question. Returns `request_id` immediately.

```json
{
  "question": "What are the payment terms?",
  "session_id": "user-abc-123",
  "metadata_filter": {"category": "legal"},
  "top_k": 5
}
```

### GET `/api/status/{request_id}`
Poll-based fallback (use WebSocket for real-time).

### WebSocket `/ws/{session_id}`
Connect once per session. Receive all answers pushed to this session.

**Server → Client message format:**
```json
{
  "type": "answer",
  "request_id": "uuid",
  "payload": {
    "answer": "The payment terms are Net 30...",
    "sources": [{"document_name": "contract.pdf", "score": 0.94, "snippet": "..."}],
    "latency_ms": 487,
    "from_cache": false
  }
}
```

---

## 📊 Qdrant vs ChromaDB — Why We Chose Qdrant

| Feature | **Qdrant** ✅ | ChromaDB |
|---------|-------------|----------|
| Async client | Native | ❌ Sync only |
| Payload filtering | ✅ Rich filter API | Basic |
| Production scaling | Cluster mode | Single node |
| Performance | HNSW + quantization | HNSW |
| Memory efficiency | On-disk storage | In-memory |
| Concurrent reads | ✅ Excellent | Mediocre (GIL) |
| Docker image | Official, tiny | Larger |

---

## ⚙️ Scaling

```bash
# Scale Celery workers for more throughput
docker compose up -d --scale worker=4

# Monitor tasks
open http://localhost:5555   # Flower dashboard

# Qdrant dashboard
open http://localhost:6333/dashboard
```

---

## 🧠 CAG Strategy

The Cache Augmented Generation layer caches LLM answers by semantic similarity:

1. Embed incoming question
2. Scan last 200 cached questions, compute cosine similarity
3. If `similarity >= 0.92` → return cached answer (**~5ms**)
4. Otherwise → full RAG pipeline → cache result for 1 hour

This dramatically reduces LLM API costs for repeated/similar queries.