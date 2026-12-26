# Backend Dockerfile — FastAPI + CPU-only PyTorch, HuggingFace Embeddings, FAISS, LangGraph
FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    HUGGINGFACE_HUB_CACHE=/cache/huggingface/hub \
    SENTENCE_TRANSFORMERS_HOME=/cache/huggingface/sentence_transformers \
    TORCH_HOME=/cache/huggingface/torch \
    VECTOR_STORE_DIR=/app/vector_store

# libgomp1 provides OpenMP runtime required by faiss-cpu / torch on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged runtime user first
RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --home-dir /home/appuser --create-home appuser

WORKDIR /app

# Install CPU-only PyTorch first to avoid CUDA/GPU wheels, then backend requirements (cached layer)
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0,<3.0.0" \
    && pip install --no-cache-dir -r requirements.txt

# Create writable storage/cache directories after pip install so dir changes keep pip cache intact
RUN mkdir -p /app/vector_store /app/session_store /app/uploads /app/outputs \
             /cache/huggingface/hub /cache/huggingface/sentence_transformers /cache/huggingface/torch \
    && chown -R appuser:appgroup /app /cache

# Copy only backend application source (never .env, vector_store, caches, or tests)
COPY --chown=appuser:appgroup app ./app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=5).read()"

# Single Uvicorn worker required because FAISS directory locks are process-local.
# Disable Uvicorn access logs because app.requests logs method/path/status/request_id
# without query strings (avoiding sheet_name/question_column leakage) or health spam.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
