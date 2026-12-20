# Frontend Dockerfile — Streamlit multipage UI (communicates strictly with FastAPI over HTTPX)
FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=true \
    STREAMLIT_CLIENT_SHOW_ERROR_DETAILS=false \
    EVALUATION_REPORTS_DIR=/app/evaluation/reports

RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --home-dir /home/appuser --create-home appuser \
    && mkdir -p /app/evaluation/reports /app/.streamlit /home/appuser/.streamlit \
    && chown -R appuser:appgroup /app /home/appuser/.streamlit

WORKDIR /app

# Install separate frontend dependencies (cached layer)
COPY frontend/requirements.txt ./frontend/requirements.txt
RUN pip install --no-cache-dir -r frontend/requirements.txt

# Copy frontend source and place config.toml at CWD so Streamlit loads project theme/security config
COPY --chown=appuser:appgroup frontend ./frontend
COPY --chown=appuser:appgroup frontend/.streamlit/config.toml /app/.streamlit/config.toml

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; body = urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5).read().decode(); assert body.strip() == 'ok'"

CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
