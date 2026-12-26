# Intelligent Cloud-Native Questionnaire Prepopulation using Agentic RAG and LLMs

An enterprise-grade document intelligence system designed to ingest complex multi-document sets (PDFs) alongside structured questionnaires (Excel), semantically extract and verify domain knowledge, and autonomously prepopulate completed Excel workbooks with accurate answers and traceable citations.

---

## Project Status: Phase 7 (Excel Questionnaire Population)

> **Current Implementation State:**
> This repository is currently in **Phase 7: Excel Questionnaire Population**. It implements:
> - Excel questionnaire ingestion (`POST /api/v1/questionnaires/upload`) and automated Excel population (`POST /api/v1/questionnaires/populate`) returning a completed `.xlsx` download.
> - Multi-PDF document ingestion (`POST /api/v1/documents/upload`) using PyMuPDF with page-by-page text extraction and original 1-based page number preservation.
> - Page-aware text chunking (`app/services/text_chunker.py`) powered by LangChain's `RecursiveCharacterTextSplitter`.
> - Local embedding generation (`app/services/embeddings.py`) using `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`, 384-dimensional vectors).
> - Local FAISS vector storage (`app/services/vector_store.py`) and semantic retrieval (`app/services/retriever.py`).
> - Evidence-grounded answer generation (`POST /api/v1/answers/generate`) powered by Google Gemini (`gemini-3.5-flash-lite` via `google-genai`), strict abstention rules, and backend-resolved citations.
>
> *Future phases will introduce containerization and cloud-native deployment.*

---

## Architecture Overview

The backend is organized cleanly into modular layers:

```
intelligent-questionnaire-rag/
├── app/
│   ├── __init__.py                  # Application package root
│   ├── main.py                      # FastAPI entrypoint, lifespan, CORS, and router registration
│   ├── api/                         # API routing layer
│   │   ├── __init__.py
│   │   └── routes/
│   │       ├── __init__.py          # Route exports
│   │       ├── answers.py           # Answer generation endpoint (POST /api/v1/answers/generate)
│   │       ├── documents.py         # PDF upload endpoint (POST /api/v1/documents/upload)
│   │       ├── health.py            # Health probe endpoint (GET /health)
│   │       └── questionnaires.py    # Questionnaire upload & populate endpoints (/upload, /populate)
│   ├── core/                        # System configuration and primitives
│   │   ├── __init__.py
│   │   └── config.py                # Typed settings using Pydantic Settings
│   ├── schemas/                     # Pydantic data schemas
│   │   ├── __init__.py
│   │   ├── answer.py                # AnswerGenerationRequest & AnswerGenerationResponse schemas
│   │   ├── chunking.py              # TextChunk & ChunkMetadata schemas
│   │   ├── document.py              # ExtractedPage & DocumentUploadResponse schemas
│   │   ├── embedding.py             # EmbeddingResult & EmbeddingBatchResponse schemas
│   │   ├── health.py                # Health response schema
│   │   ├── questionnaire.py         # ExtractedQuestion & QuestionnaireUploadResponse schemas
│   │   └── retrieval.py             # RetrievedChunk, SourceCitation & QuestionRetrievalResult schemas
│   └── services/                    # Domain and ingestion business logic
│       ├── __init__.py
│       ├── answer_generator.py      # Evidence-grounded answer generation & citation resolution
│       ├── embeddings.py            # EmbeddingProvider abstraction & HuggingFaceEmbeddingProvider
│       ├── excel_populator.py       # In-memory Excel workbook population & formatting preservation
│       ├── file_validation.py       # Shared upload size, extension, and filename sanitization
│       ├── llm_provider.py          # LLMProvider abstraction & GeminiLLMProvider (google-genai)
│       ├── pdf_parser.py            # In-memory PyMuPDF parsing and page-level extraction
│       ├── questionnaire_parser.py  # In-memory Excel parsing, validation, and row extraction
│       ├── retriever.py             # SemanticRetriever connecting embeddings, FAISS & questions
│       ├── text_chunker.py          # Page-aware LangChain RecursiveCharacterTextSplitter chunker
│       └── vector_store.py          # Local FAISS IndexFlatIP store with persistence & dedup
├── tests/
│   ├── __init__.py
│   ├── test_answers.py              # Mocked Gemini answer generation & endpoint tests
│   ├── test_chunker.py              # Text chunking & config validation tests
│   ├── test_documents.py            # PDF ingestion, validation, and page extraction tests
│   ├── test_embeddings.py           # Mocked HuggingFace embedding & error handling tests
│   ├── test_excel_population.py     # Excel population, row mapping & download endpoint tests
│   ├── test_health.py               # Health & documentation endpoint tests
│   ├── test_questionnaires.py       # Excel ingestion, validation, and parsing unit tests
│   └── test_retrieval.py            # FAISS indexing, persistence, and retrieval unit tests
├── .env.example                     # Environment configuration template
├── .gitignore                       # Git exclusion rules
├── pyproject.toml                   # Ruff and pytest tool configuration
├── requirements.txt                 # Pinned and bounded dependency constraints
└── README.md                        # Project documentation
```

---

## Prerequisites

- **Operating System**: Windows 10/11
- **Python**: Python 3.13 (64-bit)
- **PowerShell**: Windows PowerShell 5.1 or PowerShell Core 7+
- **Virtual Environment**: Pre-existing `venv` directory in workspace

---

## Setup & Execution Guide (Windows PowerShell)

Follow these steps in a PowerShell terminal within the project directory:

### 1. Activate the Virtual Environment

Reuse the existing virtual environment (`venv`). Do not create or overwrite it:

```powershell
.\venv\Scripts\Activate.ps1
```

> *Tip: If PowerShell restricts script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` in your current terminal session before activating.*

### 2. Verify Python Version

Ensure your active environment runs Python 3.13:

```powershell
python --version
```

### 3. Install Dependencies

Install the reproducible dependencies defined in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables (Optional)

Copy `.env.example` to `.env` if custom local environment variable overrides are desired:

```powershell
Copy-Item .env.example .env
```

Configurable ingestion variables:
- `MAX_UPLOAD_SIZE_BYTES`: Maximum allowed upload size in bytes (default: `52428800` = 50 MB).
- `DEFAULT_QUESTION_COLUMN`: Default question column header name to look for (default: `"Question"`).
- `MAX_PDF_PAGES`: Maximum allowed page count per uploaded PDF document (default: `1000`).

### 5. Run Static Analysis & Linter

Run Ruff to verify code quality and formatting:

```powershell
python -m ruff check .
```

To verify formatting:

```powershell
python -m ruff format --check .
```

### 6. Run the Test Suite

Execute unit and integration tests using pytest:

```powershell
python -m pytest
```

### 7. Start the Development Server

Launch the Uvicorn development server with hot reload:

```powershell
uvicorn app.main:app --reload
```

---

## API Endpoints & Usage

Once running at `http://127.0.0.1:8000`:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health status, environment, and version probe |
| `POST` | `/api/v1/questionnaires/upload` | Upload, validate, and parse an Excel (`.xlsx`) questionnaire |
| `POST` | `/api/v1/documents/upload` | Upload, validate, and extract page-level text from PDFs |
| `GET` | `/docs` | Interactive Swagger UI API documentation |
| `GET` | `/redoc` | Interactive ReDoc API documentation |
| `GET` | `/openapi.json` | OpenAPI 3.1 machine-readable specification |

---

## Questionnaire Ingestion Endpoint (`POST /api/v1/questionnaires/upload`)

### Features & Security Rules
- **In-Memory Processing**: Uploaded files are streamed in chunks and parsed directly in memory (`io.BytesIO`). No files are saved to disk.
- **Strict Format Validation**: Only `.xlsx` files are permitted. Files with renamed extensions or corrupted zip/xml contents are rejected with clear HTTP 400 responses.
- **Upload Size Limits**: Uploads exceeding `MAX_UPLOAD_SIZE_BYTES` (default: 50 MB) are rejected immediately with HTTP 413 (Content Too Large).
- **Empty File & Empty Sheet Detection**: 0-byte files or blank worksheets are rejected with explicit HTTP 400 errors.
- **Flexible Column Resolution**:
  - Automatically matches headers matching `"Question"` or common synonyms (`"Questions"`, `"Question Text"`, `"Requirements"`, etc.).
  - Supports explicit column headers passed via `?question_column=Requirement+Text`.
  - Supports column letters (e.g. `?question_column=B`) and 1-based column indices.
- **Row Preservation**: Preserves the original 1-based Excel row number for every question and generates a stable ID (e.g., `q_row_2`, `q_row_5`), skipping blank or whitespace-only cells.
- **Privacy Assurance**: Sensitive questionnaire data or extracted text is never written to log files; only metadata (filename, byte size, question count) is logged.

### Query Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `sheet_name` | `string` | *(First/active sheet)* | Optional worksheet name to target. |
| `question_column` | `string` | `"Question"` | Optional column header name or column letter (e.g., `"Question"`, `"Requirements"`, `"B"`). |
| `has_header` | `boolean` | `true` | Whether the first row of the questionnaire is a header row. |

### Example Request (`curl`)

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/questionnaires/upload?question_column=Question" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_questionnaire.xlsx"
```

### Example Response (`HTTP 200 OK`)

```json
{
  "metadata": {
    "filename": "sample_questionnaire.xlsx",
    "file_size_bytes": 14520,
    "worksheet_name": "Security Assessment",
    "question_column": "Question",
    "total_questions": 3
  },
  "questions": [
    {
      "question_id": "q_row_2",
      "row_number": 2,
      "worksheet_name": "Security Assessment",
      "question_text": "Do you enforce multi-factor authentication (MFA) for administrative access?"
    },
    {
      "question_id": "q_row_3",
      "row_number": 3,
      "worksheet_name": "Security Assessment",
      "question_text": "Are all customer data stores encrypted at rest using AES-256?"
    },
    {
      "question_id": "q_row_5",
      "row_number": 5,
      "worksheet_name": "Security Assessment",
      "question_text": "How frequently are external penetration tests conducted?"
    }
  ]
}
```

---

## PDF Document Ingestion Endpoint (`POST /api/v1/documents/upload`)

### Features & Security Rules
- **Single or Multi-File Upload**: Accepts one or multiple `.pdf` files in a single `multipart/form-data` request under the `files` field.
- **In-Memory Processing**: Uploaded PDFs are streamed in chunks and opened directly from memory via PyMuPDF (`pymupdf.open(stream=..., filetype="pdf")`). No files are saved permanently to disk, and PDF resources are closed in a guaranteed `finally` block.
- **Strict Validation**:
  - Rejects non-`.pdf` extensions and files missing the `%PDF-` magic header (`HTTP 400`).
  - Rejects zero-byte uploads (`HTTP 400`).
  - Enforces `MAX_UPLOAD_SIZE_BYTES` per file (`HTTP 413`).
  - Enforces `MAX_PDF_PAGES` per document to prevent excessive processing (`HTTP 400`).
  - Rejects corrupted/malformed PDFs and password-protected/encrypted PDFs with clear `HTTP 400` responses.
  - Sanitizes uploaded filenames so directory components are never used as filesystem paths.
- **Page-by-Page Text Extraction**: Preserves original 1-based page numbers and keeps each page's extracted text separate for citation grounding.
- **Automatic Chunking & FAISS Indexing**: Uploaded PDFs are automatically chunked, embedded with `all-MiniLM-L6-v2`, and persisted atomically into `vector_store/` while preserving previously indexed documents and skipping duplicate chunks.
- **OCR Detection**: If a PDF has zero pages with extractable text (e.g., scanned/image-only PDF), it is flagged with `requires_ocr: true` and `status: "ocr_required"` without inventing text.
- **Privacy Assurance**: Extracted document text is never logged; only sanitized metadata (`filename`, `document_id`, page counts, indexing counts) is logged.

### Current Limitations
- **OCR Not Implemented**: Scanned or image-only PDFs are detected and marked with `requires_ocr: true`, but optical character recognition (OCR) is not yet implemented.

### Example Request (`curl`)

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/documents/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "files=@security_policy.pdf" \
  -F "files=@soc2_summary.pdf"
```

### Example Response (`HTTP 200 OK`)

```json
{
  "total_documents": 1,
  "indexing_status": "indexed",
  "indexed_document_count": 1,
  "indexed_chunk_count": 2,
  "added_chunk_count": 2,
  "skipped_duplicate_count": 0,
  "documents": [
    {
      "metadata": {
        "document_id": "doc_a1b2c3d4e5f6",
        "filename": "security_policy.pdf",
        "total_pages": 2,
        "pages_with_text": 2,
        "requires_ocr": false,
        "status": "processed"
      },
      "pages": [
        {
          "page_number": 1,
          "text": "Section 1: Access Control Policy..."
        },
        {
          "page_number": 2,
          "text": "Section 2: Encryption Standards..."
        }
      ]
    }
  ]
}
```

---

## Text Chunking & Embedding Generation (Phase 4)

### What Is Text Chunking & Why Overlap Matters
- **Chunking**: Large PDF pages are split into smaller, bounded text segments using LangChain's `RecursiveCharacterTextSplitter` (`CHUNK_SIZE`, default `1000` characters) so embedding models can encode focused concepts without exceeding token limits or diluting semantic meaning.
- **Page-Boundary Preservation**: Chunking runs per page and never merges text across page boundaries. Every `TextChunk` retains its `chunk_id`, `document_id`, `filename`, 1-based `page_number`, `chunk_index`, and character offsets (`start_char`, `end_char`) for accurate downstream citations.
- **Chunk Overlap**: Consecutive chunks on the same page share an overlap window (`CHUNK_OVERLAP`, default `200` characters). Overlap prevents sentences or key compliance clauses near a split boundary from losing context.

### What Are Embeddings & How HuggingFace Sentence Transformers Work
- **Embeddings**: Dense 384-dimensional floating-point vectors that capture the semantic meaning of a text chunk, enabling similarity search between questionnaire questions and source evidence.
- **HuggingFace Provider**: `HuggingFaceEmbeddingProvider` (implementing `EmbeddingProvider`) wraps `HuggingFaceEmbeddings` from `langchain-huggingface` using `sentence-transformers/all-MiniLM-L6-v2` by default.
- **Local & Cost-Free**: Runs locally on `cpu` (or `cuda`) without requiring paid APIs or cloud credentials. Unit tests mock `HuggingFaceEmbeddings` so tests run quickly and deterministically without downloading model weights.

### Phase 4 Configuration Variables
Add or override these in `.env` (validated by Pydantic Settings; `CHUNK_OVERLAP` must be strictly less than `CHUNK_SIZE`):
- `CHUNK_SIZE`: Maximum characters per chunk (default: `1000`, minimum: `50`).
- `CHUNK_OVERLAP`: Overlapping characters between consecutive chunks (default: `200`, minimum: `0`).
- `EMBEDDING_MODEL_NAME`: HuggingFace embedding model name (default: `"sentence-transformers/all-MiniLM-L6-v2"`).
- `EMBEDDING_DEVICE`: Compute device for inference (default: `"cpu"`).
- `EMBEDDING_BATCH_SIZE`: Chunks processed per embedding batch (default: `64`).

---

## FAISS Vector Database & Semantic Retrieval (Phase 5)

### How Indexing & Persistence Work
- **FAISS Vector Store (`FaissVectorStore`)**: Uses `faiss.IndexFlatIP` with L2-normalized 384-dimensional vectors so inner-product scores equal exact cosine similarity (`[-1.0, 1.0]`).
- **Local Persistence**: Calling `store.save(directory)` writes `index.faiss` and a JSON metadata file `metadata.json` (preserving `chunk_id`, `document_id`, `filename`, `page_number`, `chunk_index`, and `chunk_text`). Calling `FaissVectorStore.load(directory)` restores the index and metadata for subsequent queries.
- **Duplicate Prevention**: Both `FaissVectorStore` and `SemanticRetriever` track indexed `chunk_id` values so re-indexing the same PDF or chunks skips duplicates without inflating the index or re-running embedding inference.

### Semantic Retrieval for Questionnaire Questions
- **`SemanticRetriever.index_documents(...)`**: Chunks one or more `ParsedDocument` objects, generates embeddings via `HuggingFaceEmbeddingProvider`, and indexes them in FAISS.
- **`SemanticRetriever.retrieve_for_questions(...)`**: Batch-embeds extracted Excel `ExtractedQuestion` objects and retrieves the top-K matching PDF chunks (`RetrievedChunk`) with cosine similarity scores and `SourceCitation` metadata (`document_id`, `filename`, `page_number`, `chunk_id`, `chunk_index`).

### Phase 5 Configuration Variables
Add or override these in `.env`:
- `VECTOR_STORE_DIR`: Local directory for persisting the FAISS index and metadata (default: `"vector_store"`).
- `RETRIEVAL_TOP_K`: Default number of top relevant chunks returned per question (default: `5`, range `1..50`).
- `RETRIEVAL_MIN_SCORE`: Minimum cosine similarity threshold for returned matches (default: `0.0`, range `-1.0..1.0`).

---

## Evidence-Grounded Answer Generation with Google Gemini (Phase 6)

### Gemini API Key & Model Configuration
Create a `.env` file in the project root (`Copy-Item .env.example .env`) and configure:
- `GEMINI_API_KEY`: Your Google Gemini API key (kept strictly in `.env`, which is excluded by `.gitignore`).
- `GEMINI_MODEL_NAME`: Gemini model ID (default: `"gemini-3.5-flash-lite"`).
- `GEMINI_THINKING_LEVEL`: Thinking level for `gemini-3.5-flash-lite` (`"LOW"`, `"MEDIUM"`, or `"HIGH"`, default: `"MEDIUM"`).
- `GEMINI_TIMEOUT_SECONDS`: Request timeout in seconds (default: `60.0`).

### Answer-Generation Workflow & Grounding Guarantees
1. `POST /api/v1/answers/generate` receives a questionnaire question (and optional `question_id`, `top_k`, `min_score`, `document_ids`).
2. `SemanticRetriever` queries the persisted FAISS index to retrieve the top-K relevant PDF chunks.
3. `AnswerGenerator` sends the question and retrieved chunks to `GeminiLLMProvider` (`google-genai` SDK) with a strict system prompt requiring structured JSON output (`LLMAnswerPayload`).
4. **Backend Citation Resolution**: The backend validates every `referenced_chunk_ids` entry against the supplied chunks. Any fabricated or unsupplied chunk ID causes the response to be rejected as `insufficient_evidence` with `citations: []`. Filenames and page numbers are always resolved from original FAISS chunk metadata, never from LLM text.
5. **Error & Insufficient-Evidence Behavior**: When no chunks are retrieved, evidence is insufficient, or Gemini fails (missing/invalid API key, rate limit, timeout, network error, malformed JSON), the service returns a consistent `AnswerGenerationResponse` with `status="insufficient_evidence"`, `evidence_sufficiency="none"`, `citations=[]`, and a sanitized `error` message.

### Example Request (`curl`)

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/answers/generate" \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d '{
    "question_id": "q_row_2",
    "question_text": "Do you enforce multi-factor authentication (MFA) for administrative access?",
    "top_k": 5
  }'
```

### Example Response (`HTTP 200 OK`)

```json
{
  "question_id": "q_row_2",
  "question_text": "Do you enforce multi-factor authentication (MFA) for administrative access?",
  "answer": "Yes, administrative access requires hardware-backed multi-factor authentication (MFA).",
  "status": "answered",
  "evidence_sufficiency": "strong",
  "citations": [
    {
      "chunk_id": "doc_a1b2c3d4e5f6_p4_c0",
      "document_id": "doc_a1b2c3d4e5f6",
      "filename": "security_policy.pdf",
      "page_number": 4,
      "similarity_score": 0.9124
    }
  ],
  "evidence_explanation": "Chunk doc_a1b2c3d4e5f6_p4_c0 explicitly states hardware-backed MFA is required for administrative logins.",
  "retrieved_chunk_count": 5,
  "model_name": "gemini-3.5-flash-lite",
  "error": null
}
```

---

## Excel Questionnaire Population (Phase 7)

### Endpoint: `POST /api/v1/questionnaires/populate`
Accepts an `.xlsx` questionnaire, extracts questions, retrieves top-K PDF chunks from the persisted FAISS index, generates evidence-grounded answers with Gemini (`gemini-3.5-flash-lite`), and returns a **new** completed `.xlsx` file (`<original_stem>_populated.xlsx`) as an in-memory download without modifying the original workbook.

### Populated Columns & Workbook Preservation
- **Preserves Original Structure**: Keeps all worksheets, existing formulas, merged cells, custom column widths, and original question text untouched.
- **Target Columns**:
  - `Answer`: Reuses an existing `"Answer"`/`"Response"` column (or `answer_column` override) if present, or appends one.
  - `Answer Status`: `answered`, `partially_answered`, or `insufficient_evidence`.
  - `Evidence Sufficiency`: `strong`, `partial`, or `none`.
  - `Source Citations`: Deduplicated `filename (p. N)` list resolved strictly from FAISS metadata (`None` when insufficient).
  - `Evidence Notes`: Concise explanation of supporting evidence, missing details, or sanitized error note.

### Complete End-to-End Workflow (PowerShell)
1. Ensure `.env` has `GEMINI_API_KEY` set.
2. Start the server: `uvicorn app.main:app --reload`
3. Upload one or more source PDFs via `POST /api/v1/documents/upload` (automatically chunks, embeds, and persists to `vector_store/`):
   ```powershell
   curl.exe -X POST "http://127.0.0.1:8000/api/v1/documents/upload" `
     -F "files=@source_policy.pdf"
   ```
4. Upload & populate a questionnaire and save the returned workbook (no server restart required):
   ```powershell
   curl.exe -X POST "http://127.0.0.1:8000/api/v1/questionnaires/populate" `
     -F "file=@sample_questionnaire.xlsx" `
     --output "sample_questionnaire_populated.xlsx"
   ```

---

## Roadmap & Planned Phases

- [x] **Phase 1: Backend Foundation**
  - FastAPI scaffolding, typed settings, modular routing, health check, testing harness, and linter configuration.
- [x] **Phase 2: Excel Questionnaire Ingestion**
  - Secure in-memory workbook ingestion, validation, row-number preservation, flexible column targeting, error handling, and test harness.
- [x] **Phase 3: PDF Document Ingestion & Text Extraction**
  - Multi-PDF ingestion with PyMuPDF, page-level text extraction, original page-number preservation, security validation, and OCR-requirement flagging.
- [x] **Phase 4: PDF Text Chunking & Embedding Generation**
  - Page-aware text chunking with LangChain `RecursiveCharacterTextSplitter`, provenance preservation, `EmbeddingProvider` abstraction, and `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`).
- [x] **Phase 5: FAISS Vector Database & Semantic Retrieval**
  - Local FAISS `IndexFlatIP` persistence, duplicate chunk prevention, multi-PDF indexing, and top-K semantic retrieval with similarity scores and source citations.
- [x] **Phase 6: Evidence-Grounded LLM Answer Generation (Google Gemini)**
  - `google-genai` SDK integration (`gemini-3.5-flash-lite`), structured JSON validation, strict abstention rules, backend citation resolution, and `POST /api/v1/answers/generate`.
- [x] **Phase 7: Questionnaire Prepopulation & Excel Export**
  - Writing grounded answers, status, sufficiency, and citations into a downloadable `.xlsx` copy via `POST /api/v1/questionnaires/populate` while preserving styles, widths, and merged cells.
- [ ] **Phase 8: Cloud-Native Architecture & Containerization**
  - Docker containerization, asynchronous worker queues, and enterprise security hardening.

## Phase 8 — Single-Agent Adaptive RAG (LangGraph)

The `/api/v1/answers/generate` and `/api/v1/questionnaires/populate` endpoints are powered by a single-agent adaptive RAG workflow (`app/services/agentic_rag.py`) built with LangGraph:

1. **Question Analysis (`analyze_question`)**: Deterministic keyword extraction and multi-part detection (0 LLM calls).
2. **FAISS Retrieval (`retrieve_evidence`)**: Semantic search against the persisted FAISS index.
3. **Evidence Evaluation (`evaluate_evidence`)**: Deterministic check on top similarity score (`AGENT_MIN_EVIDENCE_SCORE`) and keyword overlap (`AGENT_MIN_KEYWORD_OVERLAP`) (0 LLM calls).
4. **Conditional Query Rewriting (`rewrite_query`)**: Triggered only when evidence is weak and `AGENT_MAX_RETRIEVAL_RETRIES` / `AGENT_MAX_LLM_CALLS_PER_QUESTION` allow.
5. **Grounded Answer Generation (`generate_answer`)**: Calls Google Gemini with structured JSON output, treating retrieved chunks as untrusted reference data.
6. **Answer & Citation Validation (`validate_answer`)**: Deterministic verification of chunk IDs, citation presence, and completeness, with bounded correction retries (`AGENT_MAX_GENERATION_RETRIES`).
7. **Partial Answer Recovery (`recover_partial_evidence`)**: When a validated answer has `status="partially_answered"`, performs targeted FAISS retrieval for `missing_requirements` (bounded by `AGENT_MAX_PARTIAL_RECOVERY_ATTEMPTS` and `AGENT_MAX_LLM_CALLS_PER_QUESTION`), merges/deduplicates chunks, and regenerates—preserving the best supported partial answer if no new evidence is found.
8. **Finalization (`finalize_response`)**: Returns backward-compatible `AnswerGenerationResponse` with workflow metadata and distinguishes Gemini 429/503/provider errors from insufficient evidence.

## Phase 9 — RAG Evaluation and Performance Benchmarking

The `app/evaluation/` framework compares baseline **Traditional RAG** (`AnswerGenerator`) against the **LangGraph Agentic RAG** workflow (`AgenticRAGWorkflow`) on a verified benchmark dataset (`evaluation/benchmark_dataset.json`, 12 questions across `direct`, `numerical`, `multi_part`, `cross_document`, `partial_recovery`, and `unanswerable` categories).

### Execution Commands

```bash
# Offline retrieval-only benchmark (default, zero Gemini API calls)
python -m scripts.evaluate_rag --mode retrieval_only --top-k 5

# Optional question limit to conserve API quota
python -m scripts.evaluate_rag --mode retrieval_only --limit 5

# Live Gemini benchmark (explicit opt-in required; consumes Gemini quota)
python -m scripts.evaluate_rag --mode live_gemini --live-confirm --limit 3
```

Reports are written as timestamped JSON and CSV files to `evaluation/reports/` (per-question results plus aggregate metrics).

### Metric Definitions

- **Retrieval (measured deterministically over answerable questions):**
  - Initial `Precision@K`, `Recall@K`, `MRR`, and `relevant_evidence_rate` computed strictly on first-pass top-K chunks (never inflated by cumulative adaptive retries).
  - Separate cumulative adaptive retrieval metrics: `mean_cumulative_recall` and `cumulative_relevant_evidence_rate` across unique chunks gathered during retries/recovery.
- **Answer (mocked in tests / measured in live mode; omitted in `retrieval_only`):**
  - `fact_coverage_heuristic` / `completeness_heuristic_rate`: Deterministic substring match for verified `required_facts` (not semantic verification; `semantic_faithfulness_verified=False`).
  - `citation_accuracy`: Fraction of returned citations matching expected `(filename, page_number)`.
  - `evidence_faithfulness_heuristic`: Token overlap between answer and cited chunk text (heuristic proxy, not semantic entailment).
  - `unsupported_claim_heuristic_rate`: Heuristic flag when answers claim support with zero citations or fail to abstain on unanswerable questions (not a verified hallucination rate).
  - `insufficient_evidence_detection_rate`: Correct abstention on manually reviewed `unanswerable` questions.
- **Performance:** `embedding_warmup_ms` (cold-start model load reported separately) vs warm-query `mean_latency_ms`, `mean_llm_calls`, `mean_retrieval_attempts`, `mean_generation_attempts`, `provider_failure_rate`, `partial_recovery_trigger_count`, and `partial_recovery_success_rate`.

## Phase 10 — Backend Hardening, Security and Reliability

### Configuration Options
- `API_AUTH_ENABLED` (default `false`) & `API_KEY`: Enables constant-time `X-API-Key` authentication on `/api/v1/*` routes using `secrets.compare_digest`. Health probes and Swagger docs remain public.
- `CORS_ALLOWED_ORIGINS`: Explicit allowed origins (default `["http://127.0.0.1:8000", "http://localhost:8000"]`; avoids wildcard `*` with credentials).
- `MAX_UPLOAD_FILES_PER_REQUEST` (default `10`), `MAX_XLSX_UNCOMPRESSED_BYTES` (default `50 MB`), `MAX_XLSX_ZIP_ENTRIES` (default `500`), `MAX_XLSX_COMPRESSION_RATIO` (default `100.0`), and `MAX_QUESTION_LENGTH` (default `2000`).

### Protections & Limitations
- **Upload Validation**: Verifies PDF (`%PDF-`) and XLSX (`PK\x03\x04`) magic bytes, filename sanitization (directory traversal, quotes, control chars), and ZIP-bomb limits.
- **FAISS Persistence**: Per-instance and per-directory `RLock` synchronization, index backup/rollback if replacing `metadata.json` fails, and load-time validation of dimensions, vector totals, and duplicate chunk IDs without silent deletion. Note: locks are process-local (single-worker); multi-process deployments require external file locking or a dedicated vector DB.
- **LLM Reliability**: Thread-safe `generate_structured_with_meta(..., max_attempts=remaining)` eliminates shared mutable retry-counter races and caps provider retries within `AGENT_MAX_LLM_CALLS_PER_QUESTION`.
- **Observability**: `X-Request-ID` correlation middleware, standardized error payloads (`detail`, `error_code`, `request_id`), and zero-quota `/health/live` and `/health/ready` probes.
- **RAG Security**: Wraps chunk text in `<untrusted_evidence>` delimiters and neutralizes embedded delimiter tags. This reduces prompt-injection risk but does **not** guarantee complete immunity against adversarial content or hallucinations.

### Manual Verification
```bash
# Liveness and readiness probes (no Gemini calls)
curl http://127.0.0.1:8000/health/live
curl http://127.0.0.1:8000/health/ready
```
With `API_AUTH_ENABLED=true` and `API_KEY=<secret>`, authorize in Swagger UI (`/docs` → **Authorize** → `X-API-Key`).

## Phase 11 — Streamlit Frontend

A separate multipage Streamlit frontend lives in `frontend/` and communicates strictly with the FastAPI backend over HTTPX (no direct imports of FAISS, Gemini, or LangGraph).

### Implemented Pages
1. **Dashboard** (`frontend/app_pages/dashboard.py`): Live backend health (`/health`), readiness (`/health/ready`), API version, indexed vector count, workflow overview, and navigation shortcuts.
2. **Document Management** (`frontend/app_pages/documents.py`): Multiple PDF uploads via `/api/v1/documents/upload` displaying document metadata, page counts, indexing status, added chunks, and skipped duplicates (complete extracted text is collapsed by default).
3. **Questionnaire Prepopulation** (`frontend/app_pages/questionnaires.py`): Upload `.xlsx` questionnaires, preview parsed questions via `/api/v1/questionnaires/upload`, require explicit confirmation before consuming Gemini quota, populate via `/api/v1/questionnaires/populate`, preview outcomes/citations read-only, and download the original unmodified `.xlsx` bytes.
4. **Ask AI** (`frontend/app_pages/ask_ai.py`): Single-question interface calling `/api/v1/answers/generate` with optional document ID filtering, answer/citation/sufficiency rendering, and Agentic RAG telemetry (retrieval, generation, partial recovery attempts, LLM calls, and validation status).
5. **Evaluation Dashboard** (`frontend/app_pages/evaluation.py`): Controlled server-side loader for existing JSON/CSV reports in `evaluation/reports/` with Plotly comparisons of Traditional RAG vs Agentic RAG, mode badges (Offline, Mocked, Live Gemini), sample sizes, and methodology limitations. Never executes live benchmarks automatically.
6. **Settings** (`frontend/app_pages/settings.py`): Live backend connectivity check and strictly non-sensitive frontend configuration (never displays secrets).

### Frontend Installation (Windows PowerShell)
Frontend dependencies are maintained separately in `frontend/requirements.txt`:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r frontend\requirements.txt
```

### Frontend Configuration
Configure via server-side environment variables or `frontend/.streamlit/secrets.toml` (gitignored; copy from `frontend/.streamlit/secrets.toml.example`):

- `BACKEND_URL` — FastAPI base URL (default: `http://127.0.0.1:8000`)
- `BACKEND_API_KEY` — Secret sent in the `X-API-Key` header when `API_AUTH_ENABLED=true` on the backend (never exposed in the UI or logs)
- `BACKEND_TIMEOUT_SECONDS` — Request timeout for LLM endpoints (default: `180`)
- `BACKEND_UPLOAD_TIMEOUT_SECONDS` — Request timeout for PDF upload and indexing (default: `600`)
- `BACKEND_HEALTH_TIMEOUT_SECONDS` — Timeout for `/health` and `/health/ready` probes (default: `10`)
- `EVALUATION_REPORTS_DIR` — Local directory for existing JSON/CSV evaluation reports (default: `evaluation/reports`)

### Running Backend & Frontend Separately
Start the FastAPI backend in terminal 1:

```powershell
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Start the Streamlit frontend in terminal 2:

```powershell
.\venv\Scripts\Activate.ps1
$env:BACKEND_URL = "http://127.0.0.1:8000"
$env:BACKEND_API_KEY = "<your-api-key-if-auth-enabled>"
streamlit run frontend/app.py
```

### Automated Frontend Tests
Frontend API-client and UI smoke tests use mocked HTTPX responses and `streamlit.testing.v1.AppTest` (zero live Gemini calls):

```powershell
.\venv\Scripts\python.exe -m pytest tests\test_frontend.py -v
.\venv\Scripts\ruff.exe check frontend tests\test_frontend.py
```

### Current Limitations (Backend Contract)
- No backend endpoint lists previously indexed documents; Ask AI offers document IDs uploaded during the current session plus manual ID entry.
- `/api/v1/questionnaires/populate` returns raw `.xlsx` bytes without streaming progress or per-question `workflow_outcome` JSON; provider-error counts in the preview are inferred read-only from error text while preserving unmodified download bytes.
- No backend endpoint serves evaluation reports or backend-internal configuration over HTTP.

## Phase 12 — Docker Containerization

The application is containerized as two separate services (`backend` and `frontend`) orchestrated by Docker Compose (`compose.yaml`). Both run as unprivileged non-root users (`uid/gid 10001`), drop all Linux capabilities (`cap_drop: [ALL]`), enforce `no-new-privileges`, and bind ports strictly to `127.0.0.1`.

### Prerequisites (Windows)
- **Docker Desktop for Windows** with WSL 2 backend enabled and Docker Compose v2+ (`docker compose version`).
- Copy `.env.example` to `.env` and ensure `API_KEY` (non-empty) and `GEMINI_API_KEY` (for live generation) are configured. Never commit `.env`.

### Architecture & Selected Base Image
- **Base image**: `python:3.13-slim-bookworm` (Debian 12 glibc slim, matching the project's Python 3.13 target).
- **Backend (`Dockerfile`)**:
  - Installs CPU-only PyTorch (`https://download.pytorch.org/whl/cpu`) prior to `requirements.txt` so no CUDA/`nvidia-*` GPU packages are pulled.
  - Installs `libgomp1` for `faiss-cpu` / OpenMP runtime support.
  - Runs Uvicorn on `0.0.0.0:8000` with **`--workers 1`** and no `--reload` because FAISS directory locks are process-local.
  - Health check polls `GET /health/ready`.
- **Frontend (`frontend/Dockerfile`)**:
  - Installs separate dependencies from `frontend/requirements.txt`.
  - Runs Streamlit headless on `0.0.0.0:8501` with `enableCORS = true`, `enableXsrfProtection = true`, `showErrorDetails = false`, and `gatherUsageStats = false`.
  - Connects to FastAPI over the internal Docker bridge network (`BACKEND_URL=http://backend:8000`).
  - Receives `BACKEND_API_KEY` only — **`GEMINI_API_KEY` is never passed to the frontend container**.
  - Health check polls `GET /_stcore/health`.

### Environment Variables (`compose.yaml`)
- Required in `.env` or shell environment:
  - `API_KEY` — shared secret enforced by `API_AUTH_ENABLED=true` (forwarded as `API_KEY` to `backend` and `BACKEND_API_KEY` to `frontend`).
- Backend-only (optional defaults shown in `compose.yaml`):
  - `GEMINI_API_KEY`, `GEMINI_MODEL_NAME`, `GEMINI_THINKING_LEVEL`
  - `EMBEDDING_MODEL_NAME` (default `sentence-transformers/all-MiniLM-L6-v2`; `EMBEDDING_DEVICE=cpu` forced in Compose)
  - `RETRIEVAL_TOP_K`, `RETRIEVAL_MIN_SCORE`, `CHUNK_SIZE`, `CHUNK_OVERLAP`
  - Upload limits and Agentic RAG retry caps
- Frontend-only:
  - `BACKEND_TIMEOUT_SECONDS` (default `180`), `BACKEND_UPLOAD_TIMEOUT_SECONDS` (default `600`), `BACKEND_HEALTH_TIMEOUT_SECONDS` (default `10`)
  - `STREAMLIT_SERVER_MAX_UPLOAD_SIZE` (default `15`, in binary MiB — must be kept synchronized with backend `MAX_UPLOAD_SIZE_BYTES=15728640`, i.e., 15 MiB, so the browser uploader matches backend validation)

### Build, Start, Health, Logs, Restart & Stop (Windows PowerShell)
```powershell
# 1. Validate compose.yaml without printing secrets
docker compose config --quiet

# 2. Build both images
docker compose build

# 3. Start backend + frontend (frontend waits until backend is healthy)
docker compose up -d --wait

# 4. Inspect container status and health
docker compose ps

# 5. Inspect logs
docker compose logs -f backend
docker compose logs -f frontend

# 6. Restart services (preserves mounted vector store and HuggingFace cache volume)
docker compose restart

# 7. Graceful shutdown (preserves named volume and bind-mounted files)
docker compose down
```

### Local Access URLs
- **Streamlit Frontend**: `http://127.0.0.1:8501`
- **FastAPI Backend**: `http://127.0.0.1:8000`
- **FastAPI Swagger Docs**: `http://127.0.0.1:8000/docs`
- **Backend Readiness Probe**: `http://127.0.0.1:8000/health/ready`

### Persistent Storage Architecture
- `./vector_store:/app/vector_store` (backend, read/write): Bind-mounts the host FAISS index (`index.faiss`) and metadata (`metadata.json`). Existing indices are never silently replaced.
- `intelligent_questionnaire_rag_hf_cache:/cache/huggingface` (backend, named Docker volume): Persists HuggingFace / SentenceTransformers / PyTorch downloads (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `SENTENCE_TRANSFORMERS_HOME`, `TORCH_HOME`).
- `./evaluation/reports:/app/evaluation/reports:ro` (frontend, read-only): Exposes existing JSON/CSV benchmark reports to the Evaluation Dashboard without write access.

### Backup & Recovery (FAISS Vector Store)
Always back up both `index.faiss` and `metadata.json` together while the backend is stopped (or before major changes):

```powershell
# Backup
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
New-Item -ItemType Directory -Force -Path "backups\vector_store_$stamp" | Out-Null
Copy-Item "vector_store\*" "backups\vector_store_$stamp\" -Force

# Restore
docker compose stop backend
Copy-Item "backups\vector_store_<timestamp>\*" "vector_store\" -Force
docker compose start backend
```

### Troubleshooting
- **Port 8000 or 8501 already in use**: Stop any local `uvicorn` / `streamlit` process listening on those ports, or run with a temporary Compose override YAML mapping alternate host ports (`127.0.0.1:18000:8000` / `127.0.0.1:18501:8501`).
- **`API_KEY must be set` error on Compose startup**: Confirm `.env` exists in the repo root and defines a non-empty `API_KEY`.
- **401 Unauthorized on protected routes**: Ensure requests include the `X-API-Key` header matching `API_KEY` (`API_AUTH_ENABLED=true` is enforced in Compose).
- **Backend `unhealthy` on `/health/ready`**: Check `docker compose logs backend`; if `index.faiss` or `metadata.json` is corrupted or mismatched, restore both files from backup.
- **Slow first query**: The first embedding query downloads `all-MiniLM-L6-v2` into `intelligent_questionnaire_rag_hf_cache`; subsequent restarts reuse the cached model.

### Deployment Limitations
- **Local/single-host setup only**: Compose binds to `127.0.0.1` without TLS/reverse proxy; do not expose ports publicly without HTTPS termination, WAF/rate limiting, and centralized secret management.
- **Single Uvicorn worker**: Process-local FAISS `RLock` forbids multi-worker Uvicorn scaling against the same index file.
- **No automated vector-store migrations or scheduled backups**: Host bind mounts require manual or external backup automation.
- **Build-time dependency pins**: `requirements.txt` and `frontend/requirements.txt` use range constraints rather than lockfiles, so Linux builds may resolve slightly newer patch/minor releases than Windows `venv`.

## Production Readiness & Hybrid Deployment

For zero-cost hybrid deployment (Streamlit Community Cloud frontend + Oracle Cloud ARM64 Docker backend):

### Separate Local vs Production Configuration
- **Local development** (`.env.example` and code defaults in `app/core/config.py`):
  - `ENVIRONMENT=development`, `API_DOCS_ENABLED` auto-enabled, `DEMO_MODE=false`, `RATE_LIMIT_ENABLED=false`
  - Resource limits: `MAX_UPLOAD_SIZE_BYTES=52428800` (50 MB), `MAX_PDF_PAGES=1000`, `MAX_UPLOAD_FILES_PER_REQUEST=10`, `MAX_QUESTIONS_PER_WORKBOOK=25`, `MAX_LLM_CALLS_PER_WORKBOOK=60`
- **Production deployment** (`.env.production.example` and `compose.yaml` defaults):
  - `ENVIRONMENT=production`, `API_AUTH_ENABLED=true`, `API_DOCS_ENABLED=false` (disables `/docs`, `/redoc`, `/openapi.json`), `DEMO_MODE=true`
  - Resource limits: `MAX_UPLOAD_SIZE_BYTES=15728640` (15 MiB), `STREAMLIT_SERVER_MAX_UPLOAD_SIZE=15` (15 MiB frontend uploader limit; keep synchronized with `MAX_UPLOAD_SIZE_BYTES`), `MAX_PDF_PAGES=200`, `MAX_UPLOAD_FILES_PER_REQUEST=3`, `MAX_QUESTIONS_PER_WORKBOOK=25`, `MAX_LLM_CALLS_PER_WORKBOOK=60`
  - Rate limits (global per endpoint): `RATE_LIMIT_ENABLED=true`, `RATE_LIMIT_ANSWERS_PER_MINUTE=5`, `RATE_LIMIT_POPULATE_PER_MINUTE=2`, `RATE_LIMIT_UPLOAD_PER_MINUTE=2` (`429 Too Many Requests` with `Retry-After`)
  - Concurrency guard (non-queuing): `MAX_CONCURRENT_EXPENSIVE_OPS=2` (`503 Service Unavailable` with `Retry-After: 5` when busy)
  - Backend port remains bound to `127.0.0.1:8000:8000` on the host; terminate TLS in front of localhost with Caddy/Nginx or Cloudflare Tunnel.

### Public Demo Mode & Admin Indexing
- With `DEMO_MODE=true`, `POST /api/v1/documents/upload` returns `403 Forbidden` even for callers presenting a valid `X-API-Key`.
- To allow explicit administrator indexing without disabling demo mode, configure a separate `ADMIN_API_KEY` (distinct from `API_KEY`) and send **both** `X-API-Key` and `X-Admin-API-Key`. Public Streamlit deployments never hold `ADMIN_API_KEY`.

### Persistent FAISS Storage Permissions & Fresh Demo Corpus
- The backend container runs as `appuser` (`UID/GID 10001`). On Linux hosts, prepare the bind mount before starting Compose:
  ```bash
  mkdir -p ./vector_store
  sudo chown -R 10001:10001 ./vector_store
  ```
- Do **not** copy local personal/test PDFs into a public demo index. Initialize a fresh demo corpus by uploading only intended reference PDFs using your admin credentials (`X-API-Key` + `X-Admin-API-Key`).

### Streamlit Community Cloud Setup
- Point Streamlit Community Cloud to `frontend/app.py` (uses `frontend/requirements.txt` with frontend-only dependencies).
- Root `.streamlit/config.toml` supplies theme and security settings (`showErrorDetails = false`, `enableXsrfProtection = true`).
- Configure `BACKEND_URL` (`https://...`) and `BACKEND_API_KEY` (matching VM `API_KEY`) in Streamlit Cloud Secrets.

### Process-Local Rate Limiting, Concurrency & Security Limitations
- **Shared server-side client**: Streamlit Community Cloud calls FastAPI server-to-server using one shared `API_KEY`. Rate limits are therefore global per endpoint rather than keyed on spoofable `X-Forwarded-For` headers, and a shared API key does **not** provide per-user isolation.
- **Process-local state**: Both `SlidingWindowRateLimiter`, `ConcurrencyGuard`, and the FAISS directory lock (`get_dir_lock`) are in-memory and require Uvicorn `--workers 1`. Multi-worker or multi-host scaling requires Redis/external locking or edge rate limiting.
- **Shared read corpus & no delete endpoint**: Even with `DEMO_MODE=true` blocking public writes, all authorized viewers query the same vector store, and there is no HTTP endpoint to list or delete indexed documents.
- **Remaining deployment blockers**: Public HTTPS reverse proxy/tunnel in front of `127.0.0.1:8000`, edge-level rate limiting/WAF, host `10001:10001` ownership on `./vector_store`, and viewer restriction on Streamlit Community Cloud if using a single shared Gemini quota.

## Phase 13.1 — Secure Session Management Foundation

Prepares the backend for isolated anonymous multi-user sessions without changing existing RAG, FAISS, or Streamlit behavior. **Disabled by default** (`SESSION_MODE_ENABLED=false`) until session-aware indexing/retrieval and frontend integration land in subsequent phases.

### Endpoints (require `SESSION_MODE_ENABLED=true` and `X-API-Key` when `API_AUTH_ENABLED=true`)
- `POST /api/v1/sessions` (`201 Created`): Creates a session with a random `sess_<32-hex>` ID, returns a high-entropy `session_token` **once at creation** (only its SHA-256 hash is stored), and creates a dedicated directory under `SESSION_STORAGE_DIR`. Rate-limited via `RATE_LIMIT_SESSION_CREATE_PER_MINUTE`.
- `GET /api/v1/sessions/current` (`200 OK`): Requires both `X-Session-ID` and `X-Session-Token`; returns metadata without the secret token and refreshes idle activity.
- `DELETE /api/v1/sessions/current` (`200 OK`): Requires both `X-Session-ID` and `X-Session-Token`; returns `409 Conflict` if an active operation lease is held, otherwise invalidates the session immediately and removes its storage directory.

### Key Configuration
- `SESSION_MODE_ENABLED=false` (returns `404` for `/api/v1/sessions*` when disabled)
- `SESSION_STORAGE_DIR="session_store"` (gitignored and dockerignored; validated to never overlap `VECTOR_STORE_DIR`)
- `SESSION_IDLE_TIMEOUT_SECONDS=3600`, `SESSION_MAX_LIFETIME_SECONDS=14400` (`idle <= max`)
- `MAX_ACTIVE_SESSIONS=10`, `SESSION_CLEANUP_INTERVAL_SECONDS=300`
- `MAX_DOCUMENTS_PER_SESSION=5`, `MAX_VECTORS_PER_SESSION=5000`, `MAX_CONCURRENT_OPS_PER_SESSION=1`
- `RATE_LIMIT_SESSION_CREATE_PER_MINUTE=10` (applied when `RATE_LIMIT_ENABLED=true`)

### Security & Architecture Limitations
- **In-memory, single-worker registry**: Session state and locks live in process memory and require Uvicorn `--workers 1`. Server restarts drop all active session records (orphaned directories are not reused).
- **No automatic background cleanup yet**: Expired sessions without active operation leases are lazily reclaimed when `MAX_ACTIVE_SESSIONS` is reached or via `SessionManager.purge_expired_sessions()`; periodic cleanup is deferred to a later phase.
- **No RAG/FAISS/UI integration yet**: Existing `vector_store/`, retrieval, answer generation, and Streamlit frontend remain completely unchanged.

## Phase 13.2 — Session-Specific FAISS Storage

Adds isolated per-session FAISS indexing while keeping `SESSION_MODE_ENABLED=false` by default.

### Storage Isolation & Resolver (`app/services/storage_resolver.py`)
- When `SESSION_MODE_ENABLED=false`: existing shared `VECTOR_STORE_DIR` behavior is preserved.
- When `SESSION_MODE_ENABLED=true`:
  - `POST /api/v1/documents/upload` requires both `X-API-Key` (when `API_AUTH_ENABLED=true`) and valid `X-Session-ID` + `X-Session-Token`. It indexes exclusively into the authenticated session's dedicated directory under `SESSION_STORAGE_DIR` and never falls back to `VECTOR_STORE_DIR`.
  - `DEMO_MODE` blocks only shared storage when session mode is off; when session mode is on, `ADMIN_API_KEY` cannot bypass session credentials.
  - Shared-corpus retrieval/generation endpoints (`POST /api/v1/answers/generate`, `POST /api/v1/questionnaires/populate`) **fail closed** (`403 Forbidden`) until session-aware retrieval lands in a later phase.
  - `GET /health/ready` reports `{"status": "ready", "vector_store": "session_isolated"}` without requiring or exposing the shared global `VECTOR_STORE_DIR`.

### Per-Session Limits & Duplicate Handling
- Inside the session's per-directory lock, projected document and vector counts are checked **before embedding**:
  - `MAX_DOCUMENTS_PER_SESSION=5`
  - `MAX_VECTORS_PER_SESSION=5000`
  - Existing per-file size, PDF page, and per-request file-count limits remain enforced.
- Re-uploading an already-indexed document produces zero new chunks (`already_indexed`) and does **not** count against document or vector limits.
- Over-limit uploads return `400 Bad Request` without modifying the session index or calling the embedding provider.
- Failed embedding or persistence preserves the prior consistent index via existing backup/rollback.

### Session Knowledge Base Status
- `GET /api/v1/sessions/current` now includes `knowledge_base_initialized`, `document_count`, and `vector_count` read under the session's directory lock without exposing raw paths, tokens, or document contents.

### Intermediate Limitations
- Retrieval, answer generation, questionnaire population, and Streamlit UI are **not** yet session-aware; do not enable `SESSION_MODE_ENABLED=true` in public production yet.
- Automatic background cleanup of expired sessions is deferred to a later phase.

## Phase 13.3 — Session-Aware Traditional and Agentic RAG

Connects authenticated session-specific FAISS stores to retrieval, answer generation, and Excel questionnaire population while preserving `SESSION_MODE_ENABLED=false` defaults and existing non-session behavior.

### Session-Aware RAG Endpoints (when `SESSION_MODE_ENABLED=true`)
- `POST /api/v1/answers/generate`: Requires `X-API-Key` (when `API_AUTH_ENABLED=true`) plus valid `X-Session-ID` and `X-Session-Token`. Loads **only** the authenticated session's FAISS store into a fresh `SemanticRetriever` so initial retrieval, adaptive query rewriting, validation retries, and partial-answer recovery all stay strictly inside that session.
- `POST /api/v1/questionnaires/populate`: Same authentication guarantees. Resolves the session store and acquires **one** operation lease plus global concurrency permit for the full workbook (no nested per-question leases), preserving workbook formatting, question limits, and `MAX_LLM_CALLS_PER_WORKBOOK`.
- `ADMIN_API_KEY` cannot bypass session credentials on either endpoint.

### Empty vs Corrupted Session Knowledge Base Handling
- **Empty / uninitialized session KB**: Returns `400 Bad Request` (`"Session knowledge base is empty. Upload and index PDF documents first."`) without querying `VECTOR_STORE_DIR`, calling embeddings, or invoking Gemini.
- **Corrupted / unreadable session KB**: Returns `500 Internal Server Error` (`"Session knowledge base is corrupted or unreadable."`) without exposing filesystem paths or falling back to shared storage.

### Isolation Guarantees & Limitations
- Only the stateless HuggingFace embedding model weights are cached globally; zero vector-store or retriever instances are shared across requests or sessions.
- Both the session operation lease and global concurrency permit transfer into the worker thread so coroutine cancellation never releases either prematurely; `DELETE /api/v1/sessions/current` returns `409 Conflict` while answer generation or workbook population is active.
- Process-local registry/locks still require Uvicorn `--workers 1`; automatic background cleanup and Streamlit frontend session integration remain deferred. Keep `SESSION_MODE_ENABLED=false` in public production until those land.

## Phase 13.4 — Automatic Session Cleanup & Storage Protection

Adds lifecycle cleanup, safe orphan removal on restart, storage quotas with reservations, and ref-counted directory lock cleanup while keeping `SESSION_MODE_ENABLED=false` by default.

### Automatic Cleanup & Startup Orphan Handling
- When `SESSION_MODE_ENABLED=true`, FastAPI lifespan:
  1. Acquires an exclusive non-blocking OS lock file (`.session_manager.lock`) inside `SESSION_STORAGE_DIR` (uses `fcntl.flock` on POSIX, `msvcrt.locking` on Windows).
  2. Cleans up orphaned `sess_<32-hex>` directories **only** if that lock was acquired (never touches symlinks, unrelated files/dirs, or `VECTOR_STORE_DIR`).
  3. Starts a sequential background cleanup task running `purge_expired_sessions()` every `SESSION_CLEANUP_INTERVAL_SECONDS` outside the event loop, surviving cleanup errors, deferring leased sessions, retrying failed deletions via a bounded pending-cleanup queue, and shutting down cleanly on termination.
- When `SESSION_MODE_ENABLED=false`, no lock file, orphan scan, or background cleanup task is started.
- **Restart behavior**: Backend restarts invalidate all temporary in-memory sessions. `/app/session_store` is intentionally pre-created in `Dockerfile` (owned by `appuser:appgroup`, `10001:10001`) using **ephemeral container storage** (no persistent host bind mount by default in `compose.yaml`) because sessions are temporary by design.

### Storage Resource Limits & Reservations
- `MAX_SESSION_STORAGE_BYTES=104857600` (100 MB per session; `413` on breach)
- `MAX_TOTAL_SESSION_STORAGE_BYTES=1073741824` (1 GB aggregate across live, orphaned, and pending-cleanup dirs; `507` on breach)
- `MIN_FREE_DISK_BYTES=536870912` (512 MB free-space floor; `507` on breach)
- Storage accounting scans without following symlinks and includes FAISS indexes, metadata, `.tmp`, and `.bak` files.
- Projected storage is atomically reserved before embedding (released on success, failure, global `503`, and cancellation), and `FaissVectorStore.save()` verifies actual staged persistence size before committing `os.replace(...)`.
- Unused per-directory FAISS locks are reclaimed via reference counting (`acquire_dir_lock`) to avoid unbounded lock-registry growth.

### Remaining Operational Protections & Blockers
- **Separate edge/OS layers required**: In-app limits do not replace filesystem quotas or reverse-proxy request-body size limits (`client_max_body_size` / Caddy `request_body max_size`), because Starlette spools `multipart/form-data` bodies before endpoint validation.
- **SDK-level retry uncertainty**: `google-genai` transport-level HTTP retries should still be paired with hard Google AI Studio / Cloud Billing daily quota caps.
- **Shared API key & single worker**: Global per-endpoint rate limits do not provide per-user isolation behind Streamlit's shared key; single-worker (`--workers 1`) limitation remains.
- **Frontend integration pending**: Keep `SESSION_MODE_ENABLED=false` in public production until Streamlit session integration and final security verification are complete.

## Phase 13.5 — Streamlit Session Integration

Integrates the multipage Streamlit frontend with the backend temporary session lifecycle while preserving existing non-session local development behavior. **`SESSION_MODE_ENABLED` remains `false` by default** across `.env.example`, `.env.production.example`, `compose.yaml`, `frontend/config.py`, and `frontend/.streamlit/secrets.toml.example`.

### Session Lifecycle & Isolation (`frontend/session.py`)
- Session credentials (`workspace_session_id`, `workspace_session_token`) live strictly in each browser user's server-side `st.session_state` — never in module globals, shared Streamlit caches (`@st.cache_data` / `@st.cache_resource`), query parameters, URLs, logs, or persistent files.
- **Temporary workspace behavior**: Because session credentials are bound to a single Streamlit WebSocket connection, refreshing the page or opening a new tab starts a separate, empty workspace. Closing a tab may leave its previous backend workspace active until automatic expiry (`SESSION_IDLE_TIMEOUT_SECONDS` / `SESSION_MAX_LIFETIME_SECONDS`). Download generated workbooks and use **Clear workspace** before leaving.
- `BackendAPIClient` attaches `X-Session-ID` and `X-Session-Token` per request via fresh `httpx.Client` instances (zero shared mutable headers) on session status, session deletion, document upload, answer generation, and questionnaire population. Public health probes omit both `X-API-Key` and session headers.
- Sessions are created **lazily** (when starting a workspace or uploading PDFs) with zero automatic retries on creation, upload, answer generation, or workbook population.
- **Fail-closed compatibility check**: Frontend compares `SESSION_MODE_ENABLED` against backend `GET /health/ready` (`session_mode` / `vector_store == "session_isolated"`). Mismatches refuse to proceed and never silently downgrade to shared-corpus mode.
- **Idle-expiry safe**: The frontend never background-polls `GET /api/v1/sessions/current`. Status refreshes only on explicit user action or after successful uploads.

### UI Changes in Session Mode
- **Sidebar Workspace controls**: Status badge, temporary-workspace warning, doc/vector counts, expiry timestamp, manual refresh, confirmed **Clear workspace** (`DELETE /api/v1/sessions/current`), and **Start new workspace**. Active operations returning `409 Conflict` keep credentials intact without claiming backend deletion; transient outages (`503`/timeout/connection) preserve credentials for later retry.
- **Document Management**: Displays the temporary-workspace privacy notice before upload, lazily loads and caches backend-reported public limits from `/health/ready` (displayed in binary `MiB` even on direct navigation without visiting Dashboard), deduplicates repeated upload batches across reruns, resets uploader widgets via nonce on workspace clear/expiry, and syncs/refreshes session KB status after indexing.
- **Questionnaire Prepopulation**: Lazily loads and caches backend-reported upload and question-count limits from `/health/ready` (displayed in binary `MiB` even on direct navigation without visiting Dashboard), disables generation/population when the session knowledge base is empty, keeps results and downloaded `.xlsx` bytes strictly in `st.session_state`, and clears stale private state on `401` session expiry (without clearing credentials on `BACKEND_API_KEY` `401` failures).
- **Ask AI**: Disables generation when the session knowledge base is empty and keeps results strictly in `st.session_state`.
- **Public Deployment Restrictions**: In session mode, the Evaluation Dashboard is hidden from navigation and guarded at page load, and internal backend URLs / local evaluation report paths are omitted from the UI. `GEMINI_API_KEY` is never passed to the frontend.

### Error Handling
- Standardized handling covers `400`, `401` (distinguishing `session_auth` vs backend `auth`), `403`, `409`, `413`, `429` (displays `Retry-After`), `500`, `503` (displays `Retry-After`, preserves session), and `507` (storage capacity exhausted).

### Isolated Local Manual Testing (Keep Default `false` in Production)
```powershell
# Terminal 1 — FastAPI backend (use a separate local session_store/)
$env:SESSION_MODE_ENABLED = "true"
$env:API_AUTH_ENABLED = "true"
$env:API_KEY = "<local-test-api-key>"
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2 — Streamlit frontend (no GEMINI_API_KEY)
$env:SESSION_MODE_ENABLED = "true"
$env:BACKEND_URL = "http://127.0.0.1:8000"
$env:BACKEND_API_KEY = "<local-test-api-key>"
.\venv\Scripts\streamlit.exe run frontend/app.py
```

### Remaining Blockers Before Public Session Mode
- Complete Phases 13.6 and 13.7 (end-to-end session security verification, cloud deployment hardening, TLS reverse proxy / body-size limits, and Gemini billing/quota caps).
- Known backend contract limits remain: Ask AI runs the backend Agentic RAG endpoint (`POST /api/v1/answers/generate`) with no separate Traditional RAG HTTP route; single-worker (`--workers 1`) in-memory session registry; and no historical document listing endpoint.

## Phase 13.6 & 13.7 — Final Hardening, Multi-User Verification & Deployment Requirements

### Summary of Completed Session Architecture
- **Optional isolated multi-user mode** (`SESSION_MODE_ENABLED=false` by default across `.env.example`, `.env.production.example`, `compose.yaml`, `frontend/config.py`, and `frontend/.streamlit/secrets.toml.example`).
- **Session lifecycle & storage**: Cryptographically random `sess_<32-hex>` IDs, SHA-256-hashed high-entropy tokens verified via constant-time `secrets.compare_digest`, dedicated per-session FAISS indexes/metadata under `SESSION_STORAGE_DIR`, exclusive OS lock (`.session_manager.lock` — backend **fails fast** on startup if unavailable in session mode), startup orphan cleanup preserving unrelated directories, and periodic sequential cleanup deferring leased sessions.
- **Endpoints protected in session mode**:
  - `POST /api/v1/sessions` (rate-limited via `RATE_LIMIT_SESSION_CREATE_PER_MINUTE`)
  - `GET /api/v1/sessions/current` (KB counts, re-verified against concurrent deletion)
  - `DELETE /api/v1/sessions/current` (`409` while leased)
  - `POST /api/v1/documents/upload` (per-session limits, projected reservations, pre-commit aggregate storage verification)
  - `POST /api/v1/questionnaires/upload` (**Phase 13.7**: requires valid session auth even when KB is empty, dedicated `RATE_LIMIT_PREVIEW_PER_MINUTE=10`, protected by global concurrency guard + operation lease)
  - `POST /api/v1/answers/generate` & `POST /api/v1/questionnaires/populate` (**Phase 13.7**: session lease acquired **before** reading `.xlsx` bytes or loading FAISS; FAISS loading executes inside the lease and global concurrency guard)
- **Authoritative Gemini retry accounting (Phase 13.7)**: `GeminiLLMProvider` configures `google-genai` `HttpOptions(retry_options=HttpRetryOptions(attempts=1))` to disable the SDK's default 5 transport retries so application-level exponential backoff and workbook LLM budgets (`MAX_LLM_CALLS_PER_WORKBOOK`) remain authoritative.
- **Docker & dependency hygiene (Phase 13.7)**: Removed unused legacy `get_dir_lock()`, tightened `google-genai>=1.75.0,<2.0.0` (platform-neutral range), and moved storage directory creation after `pip install` in `Dockerfile` so storage changes preserve the cached CPU PyTorch layer.

### Privacy & External Processing Notice
- Uploaded documents reside only inside temporary server-side session directories and expire on inactivity (`SESSION_IDLE_TIMEOUT_SECONDS`), maximum lifetime (`SESSION_MAX_LIFETIME_SECONDS`), manual workspace reset, or backend restart.
- Relevant document excerpts and questions are sent to Google Gemini for answer generation. Clearing a workspace removes temporary backend storage only; it does not guarantee deletion of data already processed by external providers.

### Known Application Limitations
- **Single-worker process-local state**: In-memory session registry, directory locks, rate limiters, and concurrency guards require Uvicorn `--workers 1`. Restarts invalidate all active temporary sessions.
- **Semantic retrieval threshold (`0.250`)**: Preserved intentionally. Standalone synthetic marker tokens (e.g., querying an exact arbitrary code with no semantic context) may score below `AGENT_MIN_EVIDENCE_SCORE=0.250` and abstain; contextual compliance questions retrieve accurately.
- **Legacy shared corpus endpoints**: Disabled in session mode (`vector_store: "session_isolated"` on `/health/ready`); `ADMIN_API_KEY` cannot bypass session isolation.
- **No separate Traditional RAG HTTP route**: Ask AI invokes the backend Agentic RAG workflow (`POST /api/v1/answers/generate`).

### Infrastructure Requirements Still Required Before Public Deployment
These protections live outside the FastAPI/Streamlit codebase and **must** be configured before exposing the app publicly:
- **HTTPS reverse proxy**: Terminate TLS in front of `127.0.0.1:8000` (e.g., Caddy, Nginx, or Cloudflare Tunnel).
- **Aggregate request-body size limits**: Configure proxy limits (`client_max_body_size` / `request_body max_size`) because Starlette spools `multipart/form-data` bodies before route validation.
- **Edge rate limiting & anonymous abuse protection**: In-app rate limits are global per endpoint under Streamlit's shared `API_KEY` and do not isolate individual client IPs.
- **OS/filesystem quotas**: Complement in-app storage reservations and pre-commit checks for temporary upload spooling and peak staging copies (up to ~3× an existing index size during save).
- **Gemini quota caps**: Billing alerts alone are **not** hard spending caps; configure strict quota limits in Google AI Studio / Cloud Console.
- **Actual ARM64 deployment verification**: Backend and frontend Docker builds have been verified on Linux AMD64 locally; native ARM64 (`VM.Standard.A1.Flex`) build and runtime verification remain to be performed on the target Oracle host.
