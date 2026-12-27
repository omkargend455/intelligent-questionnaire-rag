# Intelligent Questionnaire Prepopulation using Agentic RAG

A document intelligence web application that automates security and compliance questionnaire prepopulation (`.xlsx`) from uploaded reference PDFs using semantic retrieval, a LangGraph Agentic RAG workflow, Google Gemini structured generation, and backend-verified page citations.

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20RAG-1C3C3C)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-3.5--flash--lite-4285F4?logo=google&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![AWS EC2](https://img.shields.io/badge/AWS-EC2-FF9900?logo=amazonec2&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-248%20passed-2EA44F)

**Live Demo:** [https://intelligent-questionnaire.duckdns.org](https://intelligent-questionnaire.duckdns.org) *(open-access public demonstration — no username or password required; **not** an enterprise production service)*

> **Public Demo Privacy Notice:** This is a public demonstration using Google Gemini's free tier. Your questions and relevant excerpts from uploaded documents may be sent to Google Gemini for AI processing. **Do not upload confidential, sensitive, personal, or proprietary information.** Use only public or synthetic test documents. See the [Gemini API Additional Terms of Service](https://aistudio.google.com/docs/terms). Workspaces are temporary and isolated per browser session; download your results and click **Clear workspace** before leaving.

**Documentation:** [Architecture](docs/ARCHITECTURE.md) · [Deployment](docs/DEPLOYMENT.md) · [Operations](docs/OPERATIONS.md) · [Testing](docs/TESTING.md)

---

## Problem Statement

Security, privacy, and compliance teams routinely complete multi-tab vendor questionnaires (`.xlsx`) by searching manually across lengthy policy PDFs, SOC reports, and architecture documents. Generic LLM wrappers frequently hallucinate answers, lose page-level provenance, break Excel workbook formatting, or expose one user's uploaded documents to another.

## Proposed Solution

This system replaces manual lookup with a grounded, auditable pipeline:

- Extracts text from PDFs in memory while preserving 1-based page numbers and document IDs.
- Indexes page-aware chunks locally on CPU using `sentence-transformers/all-MiniLM-L6-v2` and FAISS.
- Runs a deterministic-gated **LangGraph Agentic RAG** graph that evaluates evidence, rewrites weak queries, validates citations strictly against retrieved chunk IDs, and attempts targeted recovery for partially answered questions.
- Writes grounded answers, sufficiency status, and backend-resolved citations into a **new** `.xlsx` workbook copy without altering original worksheets, formulas, merged cells, or styles.
- Isolates each browser user inside a temporary, server-side workspace when running in session mode.

---

## Key Features & Engineering Highlights

- **Verifiable Citation Grounding:** Every `referenced_chunk_ids` entry returned by Gemini is checked against the actual chunks supplied for that call. Unsupplied or fabricated IDs fail validation; filenames and page numbers are resolved exclusively from FAISS metadata. This verifies evidence reference provenance, not semantic entailment or factual accuracy.
- **Explicit Abstention & Error Separation:** Missing evidence returns `insufficient_evidence` with empty citations, while Gemini rate limits, timeouts, and authentication failures are surfaced distinctly as `provider_error:*` outcomes.
- **Format-Preserving Excel Export:** Supports zero-quota question previewing (with ZIP-bomb bounds), an explicit quota-confirmation step, and format-preserving `.xlsx` exports containing `Answer`, `Answer Status`, `Evidence Sufficiency`, `Source Citations`, and `Evidence Notes`.
- **Deterministic LLM Cost & Retry Control:** Disables `google-genai` SDK transport retries (`attempts=1`) so application-level exponential backoff (`429`/`503` only) and hard caps (`6` LLM calls/question, `60` calls/workbook) remain authoritative.
- **Isolated Temporary Workspaces:** SHA-256-hashed session tokens verified in constant time, dedicated per-session FAISS directories, per-session operation leases (`HTTP 409`), storage/disk reservations (`HTTP 413`/`507`), and automatic expiry cleanup.
- **Native System, Light & Dark Themes:** Dual-mode Streamlit theme configuration (`System`, `Light`, and `Dark`) accessible via the top-right three-dot menu (`⋮`). `System` mode follows the device appearance preference by default, and native theme switching preserves active workspace state without resetting `st.session_state` or calling the backend.
- **Privacy-Safe Logging Safeguards:** Implemented safeguards verified through testing disable Uvicorn access logs, suppress PyMuPDF stderr diagnostics, log matched route templates with server-generated `log_id` values, and exclude filenames, sheet names, query strings, prompts, answers, API keys, and tokens from tested operational log paths.
- **Hardened Single-Host Deployment:** Non-root containers (`uid 10001`), localhost-only ports, Nginx TLS 1.2/1.3 reverse proxy, split static/application rate limiting, retained backend API/session authentication, UFW firewall, and key-only SSH.

---

## System Architecture

```mermaid
flowchart LR
    User["Public Visitor (HTTPS / WSS)"] --> Nginx["Nginx Reverse Proxy (TLS 1.2/1.3, auth_basic off, Rate Limits)"]
    Nginx -->|"HTTP/1.1 + WS (127.0.0.1:8501)"| FE["Streamlit Frontend (non-root uid 10001)"]
    FE -->|"HTTPX + X-API-Key + X-Session-* (rag_internal)"| BE["FastAPI Backend (--workers 1, uid 10001)"]
    BE --> Parse["PyMuPDF / OpenPyXL (in-memory)"]
    BE --> Emb["all-MiniLM-L6-v2 (CPU, HF cache volume)"]
    BE --> Sess["session_store/sess_* (ephemeral FAISS)"]
    BE -.->|"Shared mode only"| Shared["vector_store/ (FAISS)"]
    BE --> Gemini["Google Gemini API (Free Tier)"]
```

Deep dive: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Agentic RAG Workflow

Implemented as a single-agent `StateGraph` in `app/services/agentic_rag.py`:

```mermaid
flowchart TD
    Start(["START"]) --> Analyze["analyze_question (deterministic, 0 LLM)"]
    Analyze --> Retrieve["retrieve_evidence (FAISS top-K)"]
    Retrieve --> Eval["evaluate_evidence (score >= 0.25, overlap >= 0.15)"]
    Eval -->|"Sufficient + budget"| Gen["generate_answer (Gemini JSON)"]
    Eval -->|"Weak + retry + budget"| Rewrite["rewrite_query (Gemini JSON)"]
    Eval -->|"Exhausted"| Final["finalize_response"]
    Rewrite -->|"OK"| Retrieve
    Rewrite -->|"Provider error"| Final
    Gen -->|"Provider error"| Final
    Gen -->|"OK"| Validate["validate_answer (citations & completeness)"]
    Validate -->|"Pass + partially_answered + budget"| Recover["recover_partial_evidence (targeted FAISS)"]
    Validate -->|"Fail + retry + budget"| Gen
    Validate -->|"Pass / exhausted"| Final
    Recover -->|"New chunks + budget"| Gen
    Recover -->|"No new chunks / exhausted"| Final
    Final --> End(["END"])
```

- Evidence chunks are wrapped in `<untrusted_evidence>` delimiters to reduce prompt-injection risk.
- The frontend performs zero automatic retries on session creation, uploads, answer generation, or workbook population.

---

## Technology Stack

| Category | Technologies |
|---|---|
| **Frontend** | Python 3.13, Streamlit (`>=1.57`), HTTPX, Pandas, Plotly, OpenPyXL |
| **Backend API** | FastAPI, Uvicorn (`--workers 1 --no-access-log`), Pydantic v2, Pydantic Settings |
| **Document Processing** | PyMuPDF (`pymupdf`), OpenPyXL (in-memory `io.BytesIO`) |
| **Retrieval & Embeddings** | LangChain Text Splitters, LangChain HuggingFace, `sentence-transformers/all-MiniLM-L6-v2`, CPU-only PyTorch, `faiss-cpu` (`IndexFlatIP`) |
| **Agentic Orchestration & LLM** | LangGraph, Google Gemini (`google-genai`, default `gemini-3.5-flash-lite`, `thinking_level=MEDIUM`) |
| **Containerization & Edge** | Docker, Docker Compose v2, Nginx `1.24.0`, Certbot (Let's Encrypt), DuckDNS |
| **Cloud & Host Security** | AWS EC2 (`m7i-flex.large`, Ubuntu 24.04 LTS), AWS Security Group, UFW, OpenSSH hardening, `htpasswd` (bcrypt, loopback/rollback) |
| **Testing & Quality** | Pytest, Ruff, `streamlit.testing.v1.AppTest` |

---

## Application Workflows

### PDF-to-Answer Flow
1. Upload one or more `.pdf` files on **Document Management**.
2. FastAPI validates extensions, `%PDF-` magic headers, per-file size (`15 MiB` in production), file count (`3`), and page count (`200`), then extracts page text in memory.
3. Text is split per page (`1000` chars, `200` overlap), deduplicated against existing chunks, checked against workspace quotas (`5` docs, `5000` vectors, `100 MiB` storage), embedded on CPU, and saved atomically to FAISS.
4. On **Ask AI**, ask a single question (with optional `document_ids` filter) to inspect the grounded answer, citations, sufficiency level, and Agentic RAG telemetry.

### Excel Questionnaire Population Flow
1. Upload an `.xlsx` workbook on **Questionnaire Prepopulation** (`15 MiB` limit in production; `25` questions max).
2. Click **Preview parsed questions** to validate archive bounds and inspect extracted rows with **zero Gemini API calls**.
3. Check the explicit Gemini quota confirmation box and click **Generate answers & populate workbook**.
4. Review the read-only answer summary and download the newly generated `<original>_populated.xlsx` file (a format-preserving `.xlsx` export).

---

## API Endpoint Overview

Backend health routes are unauthenticated internally for container and local probes, and the FastAPI backend is not publicly exposed. All `/api/v1/*` routes enforce `X-API-Key` when `API_AUTH_ENABLED=true` and `X-Session-ID` + `X-Session-Token` when `SESSION_MODE_ENABLED=true` (except session creation). OpenAPI docs (`/docs`, `/redoc`, `/openapi.json`) are disabled in production.

| Method | Endpoint | Description | Production Rate Limit |
|---|---|---|---|
| `GET` | `/health` | Basic health, environment, and version | — |
| `GET` | `/health/live` | Lightweight liveness probe | — |
| `GET` | `/health/ready` | Readiness probe; exposes `session_mode` and public limits | — |
| `POST` | `/api/v1/sessions` | Create isolated temporary session (`201`; token returned once) | `10 / 60s` (`10` max active) |
| `GET` | `/api/v1/sessions/current` | Inspect session metadata and KB counts | — |
| `DELETE` | `/api/v1/sessions/current` | Delete session and storage (`409` while leased) | — |
| `POST` | `/api/v1/documents/upload` | Validate, extract, chunk, embed, and index PDFs | `2 / 60s` |
| `POST` | `/api/v1/questionnaires/upload` | Parse `.xlsx` preview without Gemini calls | `10 / 60s` |
| `POST` | `/api/v1/questionnaires/populate` | Populate `.xlsx` via Agentic RAG and return file | `2 / 60s` |
| `POST` | `/api/v1/answers/generate` | Generate grounded answer with citations and telemetry | `5 / 60s` |

---

## Quick Start

### Local Development (Windows PowerShell)

**Prerequisites:** Python 3.13 (64-bit) and a Google Gemini API key for live generation.

```powershell
# 1. Clone the repository and enter the directory
git clone https://github.com/omkargend455/intelligent-questionnaire-rag.git
cd intelligent-questionnaire-rag

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install backend and frontend dependencies
python -m pip install -r requirements.txt
python -m pip install -r frontend\requirements.txt

# 4. Configure environment (copy template and add GEMINI_API_KEY)
Copy-Item .env.example .env

# 5. Terminal 1 — FastAPI backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1

# 6. Terminal 2 — Streamlit frontend
$env:BACKEND_URL = "http://127.0.0.1:8000"
streamlit run frontend/app.py
```

For multi-user session mode locally, set `SESSION_MODE_ENABLED=true`, `API_AUTH_ENABLED=true`, and matching `API_KEY` / `BACKEND_API_KEY` in both terminals.

### Docker Compose

```powershell
Copy-Item .env.example .env   # Set non-empty API_KEY and GEMINI_API_KEY
docker compose config --quiet
docker compose build
docker compose up -d --wait
```

Access the local frontend at `http://127.0.0.1:8501` and backend readiness at `http://127.0.0.1:8000/health/ready`. Production variable defaults are documented in [.env.production.example](.env.production.example).

---

## AWS Deployment Architecture

The live demo runs on a single AWS EC2 instance (`m7i-flex.large`, 2 vCPU, 8 GiB RAM, 30 GB `gp3` + 2 GiB swap, Ubuntu 24.04 LTS, `ap-south-1`):

- **Edge:** Nginx `1.24.0` terminates TLS 1.2/1.3 (Let's Encrypt via Certbot + DuckDNS hostname), redirects HTTP to HTTPS while preserving `/.well-known/acme-challenge/`, serves the public Streamlit app with `auth_basic off` (while preserving loopback Basic Auth and `.htpasswd` for rollback), strips upstream `Authorization` headers, and returns `404` on `/api/` and dotfiles.
- **Containers:** `backend` (`4g` mem, `256` PIDs) and `frontend` (`1536m` mem, `128` PIDs) run as non-root `uid 10001` with `cap_drop: [ALL]`, `no-new-privileges`, `json-file` log rotation (`10m` × `3`), and localhost-only bindings (`127.0.0.1:8000` and `127.0.0.1:8501`).
- **Host Controls:** AWS security group restricts SSH (`22/tcp`) to the administrator IPv4 `/32` and allows only `80`/`443` publicly; UFW is active (`deny incoming`), and SSH is hardened for key-only auth (`AllowUsers ubuntu`).

Full setup, update, and rollback instructions: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) and [docs/OPERATIONS.md](docs/OPERATIONS.md).

---

## Security, Workspace Isolation & Resource Protection

- **Layered backend protection:** Public HTTPS allows anonymous visitors to load the Streamlit demo without a username or password, while backend API routes still enforce constant-time `X-API-Key` plus `X-Session-ID` / `X-Session-Token` verification. FastAPI (`127.0.0.1:8000`) and Streamlit (`127.0.0.1:8501`) are not exposed directly, and `GEMINI_API_KEY` is never passed to the frontend container. Private loopback Nginx (`127.0.0.1:80`) retains HTTP Basic Auth.
- **Temporary workspace lifecycle:** Session credentials live strictly in server-side `st.session_state` (no cookies, `localStorage`, or shared Streamlit caches). Refreshing the page or opening a new tab starts a separate empty workspace. Closing a tab may leave its backend workspace active until idle (`3600s`) or max-lifetime (`14400s`) expiry; use **Clear workspace** before leaving.
- **Bounded resources:** Nginx separates static asset limits (`100r/s`, `burst=200`, `64` conns) from app/WebSocket limits (`10r/s`, `burst=30`, `20` conns) with a `50m` body limit. FastAPI enforces process-local rate limits, a non-queued global concurrency guard (`2` concurrent expensive ops → `503`), per-session operation leases (`1` op → `409`), and storage/free-disk checks (`413`/`507`).
- **Synchronized upload limits:** Production enforces `15 MiB` per file in both Streamlit (`STREAMLIT_SERVER_MAX_UPLOAD_SIZE=15`) and FastAPI (`MAX_UPLOAD_SIZE_BYTES=15728640`).

---

## Verified Results

| Verification Type | Result | Scope |
|---|---|---|
| **Automated tests (`pytest`)** | **248 / 248 passed** | Unit, API, RAG, citation, logging privacy, session isolation, privacy notices, dual-mode theme config, and Streamlit `AppTest` flows (mocked external services; 1 pre-existing LangChain `JsonPlusSerializer` deprecation warning) |
| **Static analysis (`ruff`)** | **Passed** | Clean across `app`, `tests`, `frontend`, and `scripts` |
| **Manual browser checks** | **59 cumulative checks passed** | `25` Phase C checks + `6` Phase E.1.2 privacy checks + `11` Phase E.3 anonymous-access checks + `17` Phase F.5 live theme & session-mode checks *(cumulative checklist checks, not necessarily 59 unique scenarios)* |

Run locally:

```powershell
.\venv\Scripts\ruff.exe check app tests frontend scripts
.\venv\Scripts\pytest.exe -q tests
.\venv\Scripts\python.exe -m scripts.evaluate_rag --mode retrieval_only --top-k 5
```

Detailed breakdown across automated, simulated, live infrastructure, and manual checks: [docs/TESTING.md](docs/TESTING.md).

---

## Known Limitations

This project is built as an **open-access public portfolio and academic demonstration**, not an enterprise-production platform. Key limitations include:

- **Anonymous public access (no user accounts):** Anonymous visitors access the Streamlit frontend without a login. The backend `API_KEY` remains strictly server-side for frontend-to-backend calls and is never exposed to visitors, and individual workspaces use separate per-session credentials (`X-Session-ID` and `X-Session-Token`). Enterprise SSO, OIDC, and RBAC are not implemented.
- **Temporary workspaces reset on refresh:** Refreshing the page or opening a new tab starts a separate empty workspace; abandoned tabs remain until automatic expiry (`3600s` idle / `14400s` max lifetime).
- **Session-slot exhaustion & shared fairness:** `MAX_ACTIVE_SESSIONS=10` and process-local global rate limits / concurrency (`2` expensive ops → `503`) are shared across all anonymous visitors.
- **Single-worker architecture:** `--workers 1` is required because session registry, directory locks, rate limiters, and concurrency guards are process-local.
- **Unverified maximum load:** Idle EC2 resource usage has been measured, but high-concurrency stress capacity has not been tested.
- **Real-time expiry & live cert renewal unverified:** Automatic cleanup is verified with fake-clock unit tests (not a live 3600s EC2 wait), and Let's Encrypt renewal is verified via `certbot renew --dry-run` (not yet via a scheduled production renewal).
- **External LLM dependency & free-tier quota:** Generation uses Google Gemini's free tier (`gemini-3.5-flash-lite`; observed `15 RPM`, `250,000 TPM`, `500 RPD`, subject to provider change). Application endpoint limits do not guarantee provider-level quota compliance, and shared quota can be exhausted by anonymous traffic.
- **Dynamic EC2 public IP:** No Elastic IP is allocated; an EC2 stop/start (not a reboot) may assign a new public IPv4 requiring a DuckDNS `A` record update.
- **AWS budget alerts are notification-only:** A `$25/month` recurring gross cost budget (excluding credits) is configured with actual (`50%`, `80%`, `100%`) and forecast (`100%`) alerts, which notify only and are not hard spending caps.
- **Advisory privacy notices:** UI notices warn users not to submit confidential, sensitive, personal, or proprietary content, but cannot technically prevent such uploads.
- **Manual upload-limit sync:** `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` (MiB) and `MAX_UPLOAD_SIZE_BYTES` (bytes) must be kept synchronized when changed.
- **No OCR:** Scanned/image-only PDFs are flagged `requires_ocr: true` without text extraction.
- **Native theme caveats:** Theme preferences persist via browser-local storage scoped by URL pathname (same-route reload persists; direct navigation/reload on another route may revert to `System`), and Plotly bar/legend colors update on the next rerun while chart backgrounds and axis text update immediately. Full WCAG conformance has not been established.

---

## Further Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Pipelines, data flow, LangGraph orchestration, session lifecycle, and design trade-offs.
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — AWS EC2 setup, Nginx, HTTPS, security hardening, update procedures, and rollback commands.
- [docs/OPERATIONS.md](docs/OPERATIONS.md) — Day-to-day runbook, monitoring, credential rotation, troubleshooting, and emergency shutdown.
- [docs/TESTING.md](docs/TESTING.md) — Automated, simulated, live infrastructure, and manual acceptance verification details.
