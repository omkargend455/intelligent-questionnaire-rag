# Testing & Verification Summary

This document summarizes all executed verification categories for **Intelligent Questionnaire RAG** (**frontend** runtime commit `5f09a46e78c7fbe1e28bcd8f5d43af935e37ffe2`, **backend** runtime commit `8d29171f435baa65821602b9bf65b3b970b75a40`, open-access public HTTPS deployment), clearly separating automated tests, simulated/local mocked checks, live infrastructure checks, and manual production browser verification.

---

## 1. Automated Test Suite (Local)

Executed locally with mocked external services (zero live Gemini API calls):

```powershell
python -m ruff check .
python -m pytest -q
git diff --check
```

| Check | Result | Notes |
|---|---|---|
| Ruff static analysis | **PASS** | `All checks passed!` across the repository |
| Pytest suite | **PASS** | `248 passed, 1 warning in 31.85s` |
| Diff hygiene (`git diff --check`) | **PASS** | Clean (exit `0`) |
| Dual-mode theme config parity | **PASS** | `.streamlit/config.toml` and `frontend/.streamlit/config.toml` byte-for-byte identical |
| Theme config key validation | **PASS** | `49/49` Streamlit configuration keys supported with zero warnings on both `1.68.0` (local) and `1.69.0` (production); both `chartCategoricalColors` palettes contain 10 entries |
| Pre-existing warning | `LangChainPendingDeprecationWarning` | From `langgraph/cache/base/__init__.py` (`JsonPlusSerializer` default `allowed_objects`); non-blocking, not modified in this project |

### Test Coverage by Module (`tests/`)
- **Ingestion & Parsing:** `test_documents.py`, `test_questionnaires.py`, `test_chunker.py`, `test_embeddings.py`, `test_retrieval.py`
- **RAG, LLM & Excel Export:** `test_answers.py`, `test_agentic_rag.py`, `test_excel_population.py`, `test_evaluation.py`
- **Frontend & UI Consistency:** `test_frontend.py`, `test_frontend_sessions.py` (includes `AppTest` end-to-end mocked flows, direct navigation without Dashboard, lazy limits caching, readiness failure handling without invented limits, MiB formatting, temporary workspace warnings, public-demo privacy notices across all 4 core pages with single-source definition, and `compose.yaml` upload limit default)
- **Security, Sessions & Hardening:** `test_health.py`, `test_hardening.py`, `test_production_readiness.py`, `test_sessions.py`, `test_session_storage.py`, `test_session_rag.py`, `test_session_cleanup.py`, `test_phase13_7_hardening.py`
- **Logging Privacy:** `test_operational_logging.py`, `test_parser_log_privacy.py`

---

## 2. Simulated / Isolated Tests

The following behaviors were verified using controlled mocks, fake clocks, or disposable synthetic inputs without altering production TTLs or exhausting quotas:

- **Automatic session expiry & cleanup loop (`test_session_cleanup.py`):** Verified with fake clocks and isolated temp directories (orphan cleanup, leased-session deferral, retry queue, lock ownership). *Not verified over a real-time 3600s wait on live EC2.*
- **Gemini retry & budget accounting (`test_answers.py`, `test_agentic_rag.py`, `test_phase13_7_hardening.py`):** Verified `429`/`503` backoff, SDK retry disablement (`attempts=1`), and hard per-question / per-workbook call caps via mocked provider responses.
- **Malformed PDF/XLSX & unexpected exception privacy (`test_parser_log_privacy.py`, `test_operational_logging.py`):** Verified synthetic sensitive filenames, sheet names, question IDs, client `X-Request-ID` values, and exception messages do not appear in operational logs or `uvicorn.error`.
- **Two-user UI isolation (`test_frontend_sessions.py`):** Simulated two independent `AppTest` sessions confirming distinct `session_id` / `session_token` headers and isolated document histories.
- **Local browser theme verification (Streamlit `1.68.0`, mocked backend, zero Gemini calls):** Verified both shared mode (including Evaluation Dashboard Plotly JSON/CSV charts using canonical 10-entry palettes) and isolated session mode (`SESSION_MODE_ENABLED=true`) with mocked PDF upload/indexing, mocked questionnaire preview/population, mocked answer generation with citations, and workspace clearing. Switching `Dark → Light → Dark → System` preserved active workspace state, counts, expiry timestamp, previews, generated answers, and download controls. Mock backend request counters confirmed zero duplicate workspace creations (`POST /api/v1/sessions = 1`), uploads (`1`), population requests (`1`), or answer generations (`1`) during theme switching. *(Excluded from the cumulative production manual checklist count below.)*
- **Docker Compose validation (local & EC2):** Verified with `docker compose config --quiet`.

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
| HTTPS & access boundary | `HTTP /` → `301` to canonical HTTPS; **anonymous** `HTTPS /`, `/_stcore/health`, and 4 real `/static/` assets → `200` (no `WWW-Authenticate`); anonymous WSS `/_stcore/stream` → `101 Switching Protocols`; `/api/v1/sessions/current`, `/.env`, `/.git/HEAD` → `404`; loopback `127.0.0.1:80` → `401` | **PASS** |
| Backend auth retained | Missing `X-API-Key` → `401`, invalid `X-API-Key` → `401`, missing session creds → `401` (`API_AUTH_ENABLED=True`, `SESSION_MODE_ENABLED=True`, `DOCS_ENABLED=False`) | **PASS** |
| Nginx rate limiting | Bounded `45`-request burst on `/_stcore/health` returned `{'200': 32, '429': 13}` (`burst=30` + `10r/s` active) | **PASS** |
| Host hardening | SSH key-only (`00-hardening.conf`, root/password disabled, `AllowUsers ubuntu`), UFW active (`22`/`80`/`443`), AWS SG restricts SSH to admin `/32` | **PASS** |
| Nginx & Certbot config | `nginx -t` OK, service active, HTTP/HTTPS/renewal config checksums unchanged across C.3 deploy | **PASS** |
| Live session protection | Verified in prior deployment phases using disposable synthetic sessions: cross-session isolation, same-session `HTTP 409`, global concurrency guard, `HTTP 401` on unauthorized calls, API docs disabled, malformed upload rejection, and privacy-safe log inspection | **PASS** |
| Certificate renewal | `certbot renew --dry-run` succeeded on EC2 | **PASS** *(dry-run only)* |

---

## 4. Manual Browser Verification Summary (Production)

| Phase | Checks Passed | Scope |
|---|---|---|
| Phase C (restricted Basic Auth) | **25 / 25** | UI assets, `MiB` limits, uploaders, PDF indexing, Agentic RAG, citations, `.xlsx` export, refresh/new-tab, isolation, cleanup |
| Phase E.1.2 (privacy disclosures) | **6 / 6** | Updated public-demo privacy notice & terms link on Dashboard, Document Management, Ask AI, Questionnaire Prepopulation, and sidebar |
| Phase E.3 (anonymous open access) | **11 / 11** | No Basic Auth prompt, cold-cache loading, zero unexpected `/static/` `429` errors, privacy notices, PDF upload & indexing, grounded answers & citations, insufficient-evidence handling, Excel preview & population, Excel download, anonymous workspace isolation, and workspace cleanup |
| Phase F.5 (native theming, Streamlit `1.69.0`, confirmed by project owner) | **17 / 17** | `System`, `Light`, and `Dark` selector available; light and dark switching; `System` follows device preference; same-page theme persistence; readability across Dashboard, Document Management, Questionnaire Prepopulation, Ask AI, and Settings; synthetic PDF upload and indexing; workspace preservation during theme switching; Excel preview preservation; workspace cleanup; privacy and workspace notices; Evaluation Dashboard remains hidden; no new unexpected static asset `429` or JavaScript loading errors. *(Live Gemini answer generation and full Excel population were not repeated during Phase F.5.)* |
| **Cumulative manual checklist total** | **59 / 59** | *Cumulative checklist checks across production phases — not necessarily 59 unique test scenarios; local mocked browser checks in Section 2 are excluded* |

### Observed Minor Streamlit Console Behavior (Phase E.3)
- Direct multipage loading produced initial nested health and host-config requests returning `404`, followed by subsequent health and host-config requests returning `200` and a WebSocket handshake returning `101`.
- Application rendering and all functional checks passed.
- This appears likely to be Streamlit endpoint-discovery fallback behavior; the exact implementation cause was **not** independently confirmed, and **no** Nginx workaround was introduced.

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

- **Citation provenance vs factual accuracy:** Automated and manual checks verify `referenced_chunk_ids` provenance against retrieved FAISS chunks, not semantic entailment or guaranteed factual correctness.
- **Controlled workload vs maximum-load capacity:** Observed EC2 figures reflect idle/controlled testing; maximum concurrent user capacity on `m7i-flex.large` is unverified.
- **Configured vs live-observed automatic TTL cleanup:** Verified with fake-clock unit tests (`test_session_cleanup.py`), not by waiting a full real-time `3600s` idle timeout on live EC2.
- **Configured vs actual scheduled certificate renewal:** `certbot renew --dry-run` succeeded, but the first real scheduled production renewal has not yet occurred.
- **Native ARM64 Docker builds:** Builds and runtime have been verified on `linux/amd64` (EC2 `m7i-flex.large` and local Docker); ARM64 verification remains unexecuted.
- **Live Gemini evaluation benchmark:** Automated tests mock Gemini; live benchmark execution requires explicit opt-in (`--mode live_gemini --live-confirm`).
- **Accessibility & theme caveats:** Full WCAG conformance has not been established. Same-route theme preference persistence was verified, while direct navigation/reload on another route may revert to `System` due to Streamlit's pathname-scoped `localStorage` key. On live theme toggles without a rerun, Plotly chart backgrounds and axis text update immediately while categorical bar/legend colors may update on the next rerun.
