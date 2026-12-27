# Architecture

This document describes the runtime architecture, processing pipelines, isolation model, concurrency controls, and design trade-offs of **Intelligent Questionnaire RAG** (version `0.7.0`; **frontend** runtime commit `5f09a46e78c7fbe1e28bcd8f5d43af935e37ffe2`, **backend** runtime commit `8d29171f435baa65821602b9bf65b3b970b75a40` — backend image was not rebuilt during the Phase F.4 frontend-only theme deployment).

---

## 1. System Overview

The application is composed of two decoupled containerized services behind an Nginx TLS reverse proxy:

- **Frontend (`frontend/`)**: Multipage Streamlit application communicating strictly with FastAPI over HTTPX (`BACKEND_URL=http://backend:8000` on the internal Docker bridge network `rag_internal`). It never imports `faiss`, `langgraph`, `google.genai`, or `app`, and never receives `GEMINI_API_KEY`.
- **Backend (`app/`)**: FastAPI service running a single Uvicorn worker (`--workers 1 --no-access-log`) that handles PDF/XLSX validation, in-memory parsing, chunking, local CPU embeddings, FAISS vector storage, LangGraph Agentic RAG orchestration, Gemini generation, and temporary session lifecycle management.
- **Reverse Proxy (Host Nginx)**: Terminates TLS 1.2/1.3, serves the open-access public demo with `auth_basic off` on public HTTPS (while retaining Basic Auth on the private `127.0.0.1:80` loopback listener and keeping `/etc/nginx/.htpasswd` for rollback), applies per-IP rate and connection limits, strips client `Authorization` headers before proxying to Streamlit, blocks `/api/` and dotfiles, and keeps ports `8000` and `8501` inaccessible from the public internet.
- **Security Boundary Clarification**: Removing HTTP Basic Auth at the public HTTPS edge did **not** remove backend authentication. Every `/api/v1/*` call still requires constant-time `X-API-Key` verification and (except `POST /api/v1/sessions`) valid `X-Session-ID` + `X-Session-Token` credentials backed by session-isolated FAISS storage.

```mermaid
flowchart LR
    User["Public Visitor (HTTPS / WSS)"] --> Nginx["Host Nginx (TLS 1.2/1.3, auth_basic off, Rate Limits)"]
    Local["Local Loopback (127.0.0.1:80)"] --> LoopbackAuth["Nginx Loopback (Basic Auth retained)"]
    LoopbackAuth -->|"127.0.0.1:8501"| FE
    Nginx -->|"HTTP/1.1 + WS (127.0.0.1:8501)"| FE["Streamlit Frontend (non-root uid 10001)"]
    FE -->|"HTTPX + X-API-Key + X-Session-* (rag_internal)"| BE["FastAPI Backend (--workers 1, uid 10001)"]
    BE -->|"PyMuPDF / OpenPyXL (in-memory)"| Parse["Parsers & Validation"]
    BE -->|"CPU Inference (HF cache volume)"| Emb["all-MiniLM-L6-v2 Embeddings"]
    BE -->|"Per-session dirs (ephemeral)"| Sess["session_store/sess_* (FAISS)"]
    BE -.->|"Shared mode only"| Shared["vector_store/ (FAISS)"]
    BE -->|"Structured JSON (google-genai)"| Gemini["Google Gemini API (Free Tier)"]
```

### Frontend Page Structure (`frontend/app.py`)
`frontend/app.py` calls `init_session_state()` before dispatching via `st.navigation()`:

| Page | File | Purpose |
|---|---|---|
| Dashboard | `frontend/app_pages/dashboard.py` | Health/readiness probes, session-mode compatibility check, workspace vector counts, configured limits expander |
| Document Management | `frontend/app_pages/documents.py` | Multi-PDF upload, privacy notice, lazy backend limits display, batch deduplication, indexing metadata, collapsed text preview |
| Questionnaire Prepopulation | `frontend/app_pages/questionnaires.py` | `.xlsx` upload, lazy backend limits display, zero-quota question preview, explicit Gemini quota confirmation, read-only preview, unmodified `.xlsx` download |
| Ask AI | `frontend/app_pages/ask_ai.py` | Single-question Agentic RAG query with optional document ID filter, citations, and workflow telemetry |
| Evaluation Dashboard | `frontend/app_pages/evaluation.py` | Local benchmark report viewer (hidden and guarded when `SESSION_MODE_ENABLED=true`) |
| Settings | `frontend/app_pages/settings.py` | Non-sensitive connectivity and runtime configuration summary (hides backend URL and local report path in session mode) |

### Native Streamlit Theme Architecture
Both `.streamlit/config.toml` (local runs) and `frontend/.streamlit/config.toml` (copied to `/app/.streamlit/config.toml` in `frontend/Dockerfile`) are maintained byte-for-byte identically to deliver native dual-mode theming with **zero custom CSS or JavaScript**:

- **Shared `[theme]` layer:** `font = "sans serif"`, `showWidgetBorder = true`, `showSidebarBorder = true` (no `base` key, enabling Streamlit's `Custom Theme Auto` default following OS preference).
- **Separate `[theme.light]` and `[theme.dark]` palettes:** Explicit `primaryColor`, `backgroundColor`, `secondaryBackgroundColor`, `textColor`, `linkColor`, `borderColor`, `codeBackgroundColor`, and `codeTextColor`.
- **Theme-specific sidebar styling:** Dedicated `[theme.light.sidebar]` and `[theme.dark.sidebar]` sections with full contrast color sets.
- **Theme-specific dataframe styling:** `dataframeBorderColor`, `dataframeHeaderBackgroundColor`, and `dataframeHeaderTextColor` defined per mode.
- **Ten-entry categorical chart palettes:** `chartCategoricalColors` defines 10 entries per mode so Streamlit's Plotly template (`#000001`–`#000010`) substitutes all slots cleanly. In `frontend/app_pages/evaluation.py`, hardcoded bar colors were replaced with canonical system ordering (`_SYSTEM_ORDER = ("traditional_rag", "agentic_rag")`) and separate `go.Bar` traces so both systems stay visually distinct via the theme palette.
- **Minimal native menu:** `client.toolbarMode = "minimal"` is preserved alongside a concise `menu_items={"About": ...}` entry in `frontend/app.py`, which exposes **only** `System`, `Light`, `Dark`, and `About` (without Print, Record screen, Rerun, Clear cache, or Deploy).
- **Client-side switching:** Changing appearance updates Emotion's React theme context and browser `localStorage` purely client-side — no Python rerun, no `st.session_state` reset, and no backend API/RAG/session-architecture changes.

---

## 2. PDF Ingestion Pipeline

Endpoint: `POST /api/v1/documents/upload` (`app/api/routes/documents.py`)

1. **Authorization & Rate Limit**: In session mode, validates `X-API-Key`, `X-Session-ID`, and `X-Session-Token` (ignoring `DEMO_MODE` and preventing `ADMIN_API_KEY` bypass). Enforces `RATE_LIMIT_UPLOAD_PER_MINUTE` (default `2/min`).
2. **Operation Lease & Concurrency Guard**: Acquires the session operation lease (`MAX_CONCURRENT_OPS_PER_SESSION=1`, returns `409 Conflict` if busy) and a global non-queued permit (`MAX_CONCURRENT_EXPENSIVE_OPS=2`, returns `503 Service Unavailable` if full).
3. **File Validation** (`app/services/file_validation.py`):
   - Enforces `MAX_UPLOAD_FILES_PER_REQUEST` (production `3`, local `10`).
   - Enforces `MAX_UPLOAD_SIZE_BYTES` per file (production `15728640` bytes = 15 MiB, local `50 MiB`).
   - Verifies `.pdf` extension and `%PDF-` magic header; rejects zero-byte uploads.
   - Sanitizes filenames to strip path traversal, quotes, and control characters.
4. **In-Memory Parsing** (`app/services/pdf_parser.py`):
   - Opens bytes via `pymupdf.open(stream=..., filetype="pdf")`; never writes uploaded PDFs to disk.
   - Closes PDF documents in a `finally` block.
   - Enforces `MAX_PDF_PAGES` (production `200`, local `1000`).
   - Rejects encrypted/password-protected and corrupted PDFs with `HTTP 400`.
   - Suppresses PyMuPDF C-level error/warning output to prevent leaking document details to stderr.
   - Flags image-only/scanned PDFs (`requires_ocr: true`, `status: "ocr_required"`) without fabricating text (OCR is not implemented).
5. **Directory-Locked Indexing**: Under `acquire_dir_lock(store_dir)`:
   - Loads existing FAISS store (or creates a new empty store) without risking overwrite on load failure.
   - Chunks pages, identifies only **new** (non-duplicate) chunks/documents.
   - Checks projected `MAX_DOCUMENTS_PER_SESSION` (`5`), `MAX_VECTORS_PER_SESSION` (`5000`), and reserves projected storage bytes (`MAX_SESSION_STORAGE_BYTES=100 MiB`, `MAX_TOTAL_SESSION_STORAGE_BYTES=1 GiB`, `MIN_FREE_DISK_BYTES=512 MiB`) **before** embedding.
   - Embeds new chunks, adds vectors, persists atomically (with backup/rollback), and releases storage reservations in all outcomes.

```mermaid
flowchart LR
    Upload["POST /api/v1/documents/upload"] --> Auth["Auth + Rate Limit (2/min)"]
    Auth --> Lease["Session Lease (1) + Global Guard (2)"]
    Lease --> Validate["Extension, %PDF-, Size (15 MiB), Count (3)"]
    Validate --> Parse["PyMuPDF In-Memory (<= 200 pages)"]
    Parse --> Lock["acquire_dir_lock(store_dir)"]
    Lock --> Chunk["Page-Aware Chunking (1000 / 200)"]
    Chunk --> Budget["Pre-Embed Doc/Vector/Storage Check"]
    Budget --> Embed["all-MiniLM-L6-v2 (CPU, batch 64)"]
    Embed --> Save["Atomic FAISS Save (index.faiss + metadata.json)"]
```

---

## 3. Text Chunking & Embedding Generation

- **Chunking** (`app/services/text_chunker.py`):
  - Uses LangChain `RecursiveCharacterTextSplitter` with `CHUNK_SIZE=1000` and `CHUNK_OVERLAP=200` (validated so `CHUNK_OVERLAP < CHUNK_SIZE`).
  - Runs **per page** — never merges text across page boundaries.
  - Preserves deterministic `chunk_id`, `document_id`, `filename`, 1-based `page_number`, `chunk_index`, and character offsets (`start_char`, `end_char`).
- **Embeddings** (`app/services/embeddings.py`):
  - Wraps `HuggingFaceEmbeddings` (`langchain-huggingface`) behind an `EmbeddingProvider` interface.
  - Default model: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional vectors), running on `cpu` with `EMBEDDING_BATCH_SIZE=64`.
  - Model weights are cached in the named Docker volume `intelligent_questionnaire_rag_hf_cache` (`/cache/huggingface`). Only stateless model weights are shared across sessions; vector stores and retrievers are never shared.

---

## 4. FAISS Indexing & Retrieval

- **Index** (`app/services/vector_store.py`): `faiss.IndexFlatIP` with L2-normalized vectors so inner-product scores equal cosine similarity in `[-1.0, 1.0]`.
- **Persistence**: Stores `index.faiss` and `metadata.json` together inside the target directory (`session_store/sess_<32-hex>/` in session mode, `vector_store/` in shared mode). Uses temporary staging files, pre-commit size verification, backup/rollback on replacement failure, and `os.replace(...)`.
- **Load-Time Integrity**: Validates vector dimension, index-to-metadata count alignment, and rejects duplicate chunk IDs without silent deletion.
- **Deduplication**: Tracks indexed `chunk_id` values so re-uploading identical PDFs skips embedding and returns `already_indexed` without consuming document/vector quotas.
- **Retrieval** (`app/services/retriever.py`): Embeds questions, queries top-K (`RETRIEVAL_TOP_K=5`, optional override `1..50`), applies `RETRIEVAL_MIN_SCORE` (`0.0`) and optional `document_ids` filtering.
- **Locking**: `acquire_dir_lock(store_dir)` uses a process-local, reference-counted `RLock` registry so unused session locks are cleaned up when sessions expire or are deleted.

---

## 5. Agentic RAG Orchestration (LangGraph)

Endpoints `POST /api/v1/answers/generate` and `POST /api/v1/questionnaires/populate` execute `AgenticRAGWorkflow` (`app/services/agentic_rag.py`), a single-agent adaptive state graph built with LangGraph:

```mermaid
flowchart TD
    Start(["START"]) --> Analyze["analyze_question (deterministic, 0 LLM)"]
    Analyze --> Retrieve["retrieve_evidence (FAISS top-K)"]
    Retrieve --> Eval["evaluate_evidence (score >= 0.25, overlap >= 0.15)"]
    Eval -->|"Sufficient + budget"| Gen["generate_answer (Gemini JSON)"]
    Eval -->|"Weak + retry + budget"| Rewrite["rewrite_query (Gemini JSON)"]
    Eval -->|"No budget / retries exhausted"| Final["finalize_response"]
    Rewrite -->|"OK"| Retrieve
    Rewrite -->|"Provider error"| Final
    Gen -->|"Provider error"| Final
    Gen -->|"OK"| Validate["validate_answer (citations & completeness)"]
    Validate -->|"Pass + partially_answered + recovery + budget"| Recover["recover_partial_evidence (targeted FAISS)"]
    Validate -->|"Fail + retry + budget"| Gen
    Validate -->|"Pass / exhausted"| Final
    Recover -->|"New chunks + budget"| Gen
    Recover -->|"No new chunks / no budget"| Final
    Final --> End(["END"])
```

### Key Safeguards & Budgets
- **Deterministic gates**: `analyze_question` and `evaluate_evidence` consume **0 LLM calls**. Weak evidence triggers query rewriting only if `AGENT_MAX_RETRIEVAL_RETRIES=1` and budget allow.
- **Hard call budgets**:
  - `AGENT_MAX_LLM_CALLS_PER_QUESTION=6` (includes Gemini provider retries).
  - `MAX_LLM_CALLS_PER_WORKBOOK=60` (aggregate cap across one workbook population).
  - `AGENT_MAX_GENERATION_RETRIES=1`, `AGENT_MAX_PARTIAL_RECOVERY_ATTEMPTS=1`.
- **Prompt-injection mitigation**: Evidence chunks are wrapped in `<untrusted_evidence>` delimiters with embedded delimiter tags neutralized. This reduces prompt-injection risk but does not guarantee immunity against adversarial content.

---

## 6. Answer Verification & Citations

- **Structured Output**: Gemini returns `LLMAnswerPayload` JSON (`response_mime_type="application/json"`, `temperature=0.0`, `thinking_level=MEDIUM`).
- **Backend-Resolved Citations**: Every `referenced_chunk_ids` value returned by the LLM is validated strictly against the chunk IDs actually supplied in that call. Unsupplied or fabricated IDs fail validation (triggering retry if budget remains, or abstention with `citations: []`).
- **Metadata Integrity**: Citation `filename`, `page_number`, `document_id`, and `similarity_score` are always resolved from original FAISS metadata, never from LLM text.
- **Outcome Separation**: Responses distinguish genuine `insufficient_evidence` from provider failures (`workflow_outcome` prefixed with `provider_error:` plus sanitized `error` message).

---

## 7. Excel Questionnaire Population

- **Preview** (`POST /api/v1/questionnaires/upload`): Zero Gemini calls. Validates `.xlsx` extension and `PK\x03\x04` magic header, ZIP-bomb bounds (`MAX_XLSX_UNCOMPRESSED_BYTES=50 MiB`, `MAX_XLSX_ZIP_ENTRIES=500`, `MAX_XLSX_COMPRESSION_RATIO=100.0`), `MAX_QUESTION_LENGTH=2000`, and `MAX_QUESTIONS_PER_WORKBOOK=25`. Parses strictly in memory (`io.BytesIO`), preserving original 1-based row numbers and worksheet names.
- **Populate** (`POST /api/v1/questionnaires/populate`):
  - Acquires **one** session operation lease and **one** global concurrency permit for the entire workbook (no nested per-question leases).
  - Executes `AgenticRAGWorkflow` per question while tracking remaining `MAX_LLM_CALLS_PER_WORKBOOK`.
  - Writes a **new** in-memory workbook (`<stem>_populated.xlsx`) preserving worksheets, formulas, merged cells, styles, widths, and original question text (`app/services/excel_populator.py`).
  - Reuses or appends target columns: `Answer`, `Answer Status`, `Evidence Sufficiency`, `Source Citations`, and `Evidence Notes`.
- **Frontend preview contract**: `/populate` returns raw `.xlsx` bytes (no streaming progress or per-question `workflow_outcome` JSON). The frontend inspects a read-only copy to display row tallies and heuristically infers provider-error rows, while preserving exact unmodified bytes for download.

---

## 8. Session Lifecycle & Isolation

When `SESSION_MODE_ENABLED=true`:

```mermaid
stateDiagram-v2
    [*] --> Created: POST /api/v1/sessions (201)
    Created --> Active: Valid X-Session-ID + X-Session-Token
    Active --> Leased: Upload / Preview / Answer / Populate
    Leased --> Active: Operation finishes (lease released)
    Leased --> Leased: DELETE returns 409 Conflict
    Active --> Deleted: DELETE /api/v1/sessions/current (200)
    Active --> Expired: Idle >= 3600s or Age >= 14400s
    Expired --> [*]: Background sweep (every 300s) removes dir
    Deleted --> [*]: Storage dir deleted immediately
```

- **Identifiers & Auth**: Random `sess_<32-hex>` ID and high-entropy token returned **once** at creation; only its SHA-256 hash is stored and compared in constant time via `secrets.compare_digest`.
- **Storage Isolation** (`app/services/storage_resolver.py`): Resolves exclusively to `SESSION_STORAGE_DIR/sess_<32-hex>/`, never falling back to `VECTOR_STORE_DIR`. `ADMIN_API_KEY` cannot bypass session credentials. `SESSION_STORAGE_DIR` is validated never to overlap `VECTOR_STORE_DIR`.
- **Empty vs Corrupted KB**: Uninitialized session KBs return `HTTP 400` without invoking embeddings or Gemini; corrupted session stores return `HTTP 500` without exposing filesystem paths.
- **Process Ownership & Cleanup**: On startup, backend acquires an exclusive non-blocking OS lock file (`.session_manager.lock`), failing fast if unavailable. It removes orphaned `sess_<32-hex>` directories (never symlinks or unrelated paths) and runs `_session_cleanup_loop` every `SESSION_CLEANUP_INTERVAL_SECONDS=300`, deferring leased sessions and retrying failed deletions via a bounded queue.
- **Frontend Isolation** (`frontend/session.py`): Credentials live strictly in each user's server-side `st.session_state` (zero `@st.cache_data` / `@st.cache_resource`, zero cookies, zero URL query params). The frontend fails closed if its `SESSION_MODE_ENABLED` setting disagrees with `GET /health/ready`, creates sessions lazily, never background-polls `GET /api/v1/sessions/current` (preserving idle expiry), and clears private state on `401` session expiry without wiping credentials on `BACKEND_API_KEY` errors or transient `503`/timeout failures.

---

## 9. Concurrency Controls & Rate Limits

All backend limits are **process-local** (`app/core/rate_limit.py`) and intentionally global per endpoint because Streamlit calls FastAPI with one shared server-side `API_KEY`.

| Layer | Control | Production Value | Reject Response |
|---|---|---|---|
| **Nginx (static)** | `location /static/` req / conn | `100r/s` (`burst=200 nodelay`) / `64` conns | `429` / `503` |
| **Nginx (app/WS)** | `/`, `/_stcore/*`, `/media/`, uploads | `10r/s` (`burst=30`) / `20` conns | `429` / `503` |
| **Nginx body size** | `client_max_body_size` | `50m` | `413` |
| **Streamlit uploader** | `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` | `15` MiB | Client-side rejection |
| **FastAPI sessions** | `POST /api/v1/sessions` | `10 / 60s` (`MAX_ACTIVE_SESSIONS=10`) | `429` + `Retry-After` |
| **FastAPI uploads** | `POST /api/v1/documents/upload` | `2 / 60s` | `429` + `Retry-After` |
| **FastAPI preview** | `POST /api/v1/questionnaires/upload` | `10 / 60s` | `429` + `Retry-After` |
| **FastAPI answers** | `POST /api/v1/answers/generate` | `5 / 60s` | `429` + `Retry-After` |
| **FastAPI populate** | `POST /api/v1/questionnaires/populate` | `2 / 60s` | `429` + `Retry-After` |
| **Global concurrency** | `MAX_CONCURRENT_EXPENSIVE_OPS` | `2` (non-queuing) | `503` + `Retry-After: 5` |
| **Per-session lease** | `MAX_CONCURRENT_OPS_PER_SESSION` | `1` | `409 Conflict` |

Permit ownership transfers into the worker thread inside `run_with_concurrency_guard()` so asyncio cancellation cannot release a permit or session lease while blocking work is still executing.

---

## 10. Error Handling, Logging Privacy & Retries

- **Gemini Retry Strategy** (`app/services/llm_provider.py`):
  - `google-genai` SDK transport retries are explicitly disabled (`HttpRetryOptions(attempts=1)`) so application-level retry logic remains authoritative for backoff and call-budget accounting.
  - Only transient `429` and `503` `APIError` responses are retried, up to `GEMINI_MAX_RETRIES=2` (capped by remaining question/workbook budget) with exponential backoff `GEMINI_RETRY_BASE_DELAY_SECONDS * 2^attempt` (`1s`, `2s`).
  - Frontend (`frontend/api_client.py`) performs **zero** automatic retries on session creation, upload, answer generation, or workbook population.
- **Standardized Error Payloads** (`app/main.py`): Returns `{ "detail", "error_code", "request_id" }` (plus `errors` list on `422`). Unhandled exceptions are caught inside `request_correlation_middleware` before Starlette's `ServerErrorMiddleware` can dump raw tracebacks or messages into `uvicorn.error`.
- **Privacy-Safe Operational Logging**:
  - Only exact leaf loggers are configured at `INFO` (`app.requests`, `app.lifecycle`, `app.services.session_manager`); Uvicorn access logging is disabled (`--no-access-log`).
  - Logs record matched FastAPI route templates (or `<unmatched>`), HTTP status codes, safe error categories, aggregate counts, and a server-generated `log_id` (client-supplied `X-Request-ID` is echoed in responses only and never logged).
  - Filenames, worksheet names, question IDs, query strings, document contents, answers, API keys, and session tokens are excluded from logs.

---

## 11. Architecture Decisions & Trade-offs

| Decision | Rationale | Trade-off |
|---|---|---|
| Single Uvicorn worker (`--workers 1`) | Matches `m7i-flex.large` capacity and avoids Redis/distributed lock complexity | Process-local session registry, locks, rate limits, and concurrency guards; cannot scale horizontally without redesign |
| Ephemeral per-session FAISS directories | Strong isolation with zero database overhead and automatic cleanup | Backend restarts invalidate all active temporary sessions |
| Server-side `st.session_state` only | Eliminates browser cookie/token persistence and cross-user leakage risks | Browser refresh or new tab starts a separate empty workspace |
| Local CPU embeddings (`all-MiniLM-L6-v2`) | Zero per-embedding API cost and full locality of document vectors | ~550 MiB idle backend RAM; cold-start model load on fresh cache |
| Open-access HTTPS edge + backend auth | Allows frictionless public demo access while preserving backend `X-API-Key` and session isolation | Shared Gemini free-tier quota and `MAX_ACTIVE_SESSIONS=10` cap remain exposed to anonymous traffic |
| Lazy `/health/ready` limits loading | Keeps upload/question pages accurate on direct navigation without polling | Requires keeping `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` manually synced with `MAX_UPLOAD_SIZE_BYTES` |
