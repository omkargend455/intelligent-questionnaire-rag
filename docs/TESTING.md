# Testing & Verification Summary

This document summarizes all executed verification categories for **Intelligent Questionnaire RAG** (deployed commit `f7a2b7e5f13f2c8eacdb65e34a60df5d4b6759c5`), clearly separating automated tests, simulated tests, live infrastructure checks, and manual browser acceptance results.

---

## 1. Automated Test Suite (Local)

Executed locally with mocked external services (zero live Gemini API calls):

```powershell
.\venv\Scripts\ruff.exe check app tests frontend scripts
.\venv\Scripts\pytest.exe -q tests
```

| Check | Result | Notes |
|---|---|---|
| Ruff static analysis | **PASS** | `All checks passed!` across `app`, `tests`, `frontend`, `scripts` |
| Pytest suite | **PASS** | `241 passed, 1 warning in 24.93s` |
| Pre-existing warning | `LangChainPendingDeprecationWarning` | From `langgraph/checkpoint/serde/jsonplus.py` (`JsonPlusSerializer` default `allowed_objects`); non-blocking, not modified in this project |

### Test Coverage by Module (`tests/`)
- **Ingestion & Parsing:** `test_documents.py`, `test_questionnaires.py`, `test_chunker.py`, `test_embeddings.py`, `test_retrieval.py`
- **RAG, LLM & Excel Export:** `test_answers.py`, `test_agentic_rag.py`, `test_excel_population.py`, `test_evaluation.py`
- **Frontend & UI Consistency:** `test_frontend.py`, `test_frontend_sessions.py` (includes `AppTest` end-to-end mocked flows, direct navigation without Dashboard, lazy limits caching, readiness failure handling without invented limits, MiB formatting, temporary workspace warnings, and `compose.yaml` upload limit default)
- **Security, Sessions & Hardening:** `test_health.py`, `test_hardening.py`, `test_production_readiness.py`, `test_sessions.py`, `test_session_storage.py`, `test_session_rag.py`, `test_session_cleanup.py`, `test_phase13_7_hardening.py`
- **Logging Privacy:** `test_operational_logging.py`, `test_parser_log_privacy.py`

---

## 2. Simulated / Isolated Tests

The following behaviors were verified using controlled mocks, fake clocks, or disposable synthetic inputs without altering production TTLs or exhausting quotas:

- **Automatic session expiry & cleanup loop (`test_session_cleanup.py`):** Verified with fake clocks and isolated temp directories (orphan cleanup, leased-session deferral, retry queue, lock ownership). *Not verified over a real-time 3600s wait on live EC2.*
- **Gemini retry & budget accounting (`test_answers.py`, `test_agentic_rag.py`, `test_phase13_7_hardening.py`):** Verified `429`/`503` backoff, SDK retry disablement (`attempts=1`), and hard per-question / per-workbook call caps via mocked provider responses.
- **Malformed PDF/XLSX & unexpected exception privacy (`test_parser_log_privacy.py`, `test_operational_logging.py`):** Verified synthetic sensitive filenames, sheet names, question IDs, client `X-Request-ID` values, and exception messages do not appear in operational logs or `uvicorn.error`.
- **Two-user UI isolation (`test_frontend_sessions.py`):** Simulated two independent `AppTest` sessions confirming distinct `session_id` / `session_token` headers and isolated document histories.
- **Docker Compose validation (local):** Verified with a temporary empty env file and dummy `API_KEY` (`MAX_UPLOAD_SIZE_BYTES: "15728640"`, `STREAMLIT_SERVER_MAX_UPLOAD_SIZE: "15"`).

---

## 3. Live Infrastructure & Security Verification (AWS EC2)

Executed directly against the deployed EC2 instance and public HTTPS domain:

| Category | Verification | Result |
|---|---|---|
| Container health | `backend` and `frontend` healthy, `RESTARTS=0`, `OOM=false` | **PASS** |
| Frontend-only deploy | Backend container ID, image ID, and `StartedAt` unchanged across C.3 deploy | **PASS** |
| Effective upload limits | Running Streamlit PID 1 env `STREAMLIT_SERVER_MAX_UPLOAD_SIZE=15`, `server.maxUploadSize == 15` (`environment variable`), backend `MAX_UPLOAD_SIZE_BYTES=15728640` | **PASS** |
| Data & config integrity | `.env` SHA-256 unchanged (`600 ubuntu:docker`), `vector_store` unchanged (`10001:10001`), HF cache volume intact, `session_store` count untouched (`2`) | **PASS** |
| Port isolation | `8000` & `8501` bound strictly to `127.0.0.1`; external TCP checks from Windows returned `False` | **PASS** |
| HTTPS & auth gates | `HTTP /` → `301` to canonical HTTPS; unauthenticated `HTTPS /`, `/_stcore/health`, `/static/js/index.js` → `401`; `/api/v1/sessions/current` & `/.env` → `404` | **PASS** |
| Host hardening | SSH key-only (`00-hardening.conf`, root/password disabled, `AllowUsers ubuntu`), UFW active (`22`/`80`/`443`), AWS SG restricts SSH to admin `/32` | **PASS** |
| Nginx & Certbot config | `nginx -t` OK, service active, HTTP/HTTPS/renewal config checksums unchanged across C.3 deploy | **PASS** |
| Live session protection | Verified in prior deployment phases using disposable synthetic sessions: cross-session isolation, same-session `HTTP 409`, global concurrency guard, `HTTP 401` on unauthorized calls, API docs disabled, malformed upload rejection, and privacy-safe log inspection | **PASS** |
| Certificate renewal | `certbot renew --dry-run` succeeded on EC2 | **PASS** *(dry-run only)* |

---

## 4. Manual Browser Acceptance Testing

All **25/25** manual browser acceptance checks passed against `https://intelligent-questionnaire.duckdns.org` using demo credentials and synthetic documents, covering:

- Basic Auth login and clean Streamlit UI loading (zero CSS/JS loading failures or `/static/` HTTP `429` errors after Phase C.1 fix).
- Direct navigation to Document Management and Questionnaire Prepopulation displaying backend limits in binary `MiB` without visiting Dashboard first.
- PDF and XLSX uploaders displaying `15 MB` per file and rejecting oversized files client-side.
- Temporary workspace warning displayed in both the privacy notice and workspace sidebar.
- PDF upload, text extraction, chunking, embedding, and FAISS indexing.
- Agentic RAG answer generation, validation, source citations, and insufficient-evidence abstention.
- Excel questionnaire preview, explicit quota confirmation, workbook population, and unmodified `.xlsx` download.
- Refresh and new-tab behavior creating a separate empty workspace as documented.
- Normal vs incognito browser session isolation.
- Explicit workspace deletion (**Confirm delete workspace** → **Clear workspace**).

---

## 5. Observed Resource Utilization (Idle Post-C.3 Deployment)

Measured via `docker stats --no-stream`, `free -h`, and `df -h` on `m7i-flex.large` (2 vCPU, 7.6 GiB usable RAM, 2 GiB swap, 29G root filesystem):

| Metric | Backend | Frontend | Host |
|---|---|---|---|
| CPU | `0.15%` | `0.43%` | — |
| Memory | `549.2 MiB / 4 GiB` | `71.74 MiB / 1.5 GiB` *(132.2 MiB pre-restart after browser use)* | `6.3 GiB` available / `7.6 GiB` |
| Swap | — | — | `0 B / 2.0 GiB` |
| PIDs | `12 / 256` | `9 / 128` *(13 pre-restart)* | — |
| Disk (`/`) | — | — | `10G / 29G` (`36%`, `19G` avail) |

These figures reflect **idle post-deployment state**, not peak multi-user load.

---

## 6. Known Testing Limitations

The following items have **not** been verified and must not be claimed as passed:

- **Maximum-load / stress capacity:** No unbounded or high-concurrency load testing was executed; maximum sustainable concurrent users on `m7i-flex.large` is unverified.
- **Real-time automatic TTL cleanup:** Verified with fake-clock unit tests (`test_session_cleanup.py`), not by waiting a full real-time `3600s` idle timeout on live EC2.
- **Actual scheduled certificate renewal:** `certbot renew --dry-run` succeeded, but the first real scheduled production renewal has not yet occurred.
- **Native ARM64 Docker builds:** Builds and runtime have been verified on `linux/amd64` (EC2 `m7i-flex.large` and local Docker); ARM64 verification remains unexecuted.
- **Live Gemini evaluation benchmark:** Automated tests mock Gemini; live benchmark execution requires explicit opt-in (`--mode live_gemini --live-confirm`).
