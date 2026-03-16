# ─────────────────────────────────────────────────
# Stage 1 — Builder: compile wheels & install deps
# ─────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System packages required to compile native Python extensions
# (e.g. gevent, sentence-transformers, tiktoken)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# Create an isolated venv so we can copy only it to runtime
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python deps (cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir --timeout 120 -r requirements.txt

# ─────────────────────────────────────────────────
# Stage 2 — Runtime: lean production image
# ─────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Labels
LABEL maintainer="meetdhamecha123"
LABEL description="RAG Chatbot – FastAPI + Celery + Qdrant"

# Non-root user for security + curl for healthcheck
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid appuser --create-home appuser

WORKDIR /app

# Copy the pre-built virtual-env (no compilers in this stage)
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Prevent Python from writing .pyc files & enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Copy application source
COPY --chown=appuser:appuser . .

# Switch to non-root user
USER appuser

# FastAPI default port
EXPOSE 8000

# Health-check for the API container
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import httpx; httpx.get('http://localhost:8000/api/health', timeout=4).raise_for_status()"]

# Default entrypoint (docker-compose overrides for worker & flower)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
