# Intelligent Cloud-Native Questionnaire Prepopulation using Agentic RAG and LLMs

An enterprise-grade document intelligence system designed to ingest complex multi-document sets (PDFs) alongside structured questionnaires (Excel), semantically extract and verify domain knowledge, and autonomously prepopulate completed Excel workbooks with accurate answers and traceable citations.

---

## Project Status: Phase 3 (PDF Document Ingestion & Text Extraction)

> **Current Implementation State:**
> This repository is currently in **Phase 3: PDF Document Ingestion and Text Extraction**. It implements:
> - Excel questionnaire ingestion (`POST /api/v1/questionnaires/upload`) with row-number preservation and flexible column resolution.
> - Multi-PDF document ingestion (`POST /api/v1/documents/upload`) using PyMuPDF with page-by-page text extraction and original 1-based page number preservation.
> - Strict validation for file extensions, magic headers, zero-byte files, upload size limits, maximum page counts, corrupted files, and encrypted PDFs.
> - Detection of image-only/scanned PDFs (`requires_ocr: true`) without fabricating text.
> - Zero permanent disk persistence and privacy-safe logging (no document or questionnaire content logged).
>
> *Future phases will introduce OCR, semantic chunking, embeddings, vector retrieval, and agentic RAG.*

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
│   │       ├── documents.py         # PDF upload endpoint (POST /api/v1/documents/upload)
│   │       ├── health.py            # Health probe endpoint (GET /health)
│   │       └── questionnaires.py    # Questionnaire upload endpoint (POST /api/v1/questionnaires/upload)
│   ├── core/                        # System configuration and primitives
│   │   ├── __init__.py
│   │   └── config.py                # Typed settings using Pydantic Settings
│   ├── schemas/                     # Pydantic data schemas
│   │   ├── __init__.py
│   │   ├── document.py              # ExtractedPage & DocumentUploadResponse schemas
│   │   ├── health.py                # Health response schema
│   │   └── questionnaire.py         # ExtractedQuestion & QuestionnaireUploadResponse schemas
│   └── services/                    # Domain and ingestion business logic
│       ├── __init__.py
│       ├── file_validation.py       # Shared upload size, extension, and filename sanitization
│       ├── pdf_parser.py            # In-memory PyMuPDF parsing and page-level extraction
│       └── questionnaire_parser.py  # In-memory Excel parsing, validation, and row extraction
├── tests/
│   ├── __init__.py
│   ├── test_documents.py            # PDF ingestion, validation, and page extraction tests
│   ├── test_health.py               # Health & documentation endpoint tests
│   └── test_questionnaires.py       # Excel ingestion, validation, and parsing unit tests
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
- `MAX_UPLOAD_SIZE_BYTES`: Maximum allowed upload size in bytes (default: `10485760` = 10 MB).
- `DEFAULT_QUESTION_COLUMN`: Default question column header name to look for (default: `"Question"`).
- `MAX_PDF_PAGES`: Maximum allowed page count per uploaded PDF document (default: `200`).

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
- **Upload Size Limits**: Uploads exceeding `MAX_UPLOAD_SIZE_BYTES` (default: 10MB) are rejected immediately with HTTP 413 (Content Too Large).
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
- **Page-by-Page Text Extraction**: Preserves original 1-based page numbers and keeps each page's extracted text separate for future citation grounding.
- **OCR Detection**: If a PDF has zero pages with extractable text (e.g., scanned/image-only PDF), it is flagged with `requires_ocr: true` and `status: "ocr_required"` without inventing text.
- **Privacy Assurance**: Extracted document text is never logged; only sanitized metadata (`filename`, `document_id`, page counts, OCR flag) is logged.

### Current Limitations
- **OCR Not Implemented**: Scanned or image-only PDFs are detected and marked with `requires_ocr: true`, but optical character recognition (OCR) is not yet implemented in Phase 3.
- **No Chunking or RAG Yet**: Text chunking, vector embeddings, semantic search, and LLM answer generation will be implemented in subsequent phases.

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

## Roadmap & Planned Phases

- [x] **Phase 1: Backend Foundation**
  - FastAPI scaffolding, typed settings, modular routing, health check, testing harness, and linter configuration.
- [x] **Phase 2: Excel Questionnaire Ingestion**
  - Secure in-memory workbook ingestion, validation, row-number preservation, flexible column targeting, error handling, and test harness.
- [x] **Phase 3: PDF Document Ingestion & Text Extraction**
  - Multi-PDF ingestion with PyMuPDF, page-level text extraction, original page-number preservation, security validation, and OCR-requirement flagging.
- [ ] **Phase 4: Chunking, Indexing & Hybrid Vector Retrieval**
  - Vector embeddings generation, dense & keyword hybrid search, provenance mapping, and metadata filtering.
- [ ] **Phase 5: Agentic RAG Reasoning & Citation Grounding**
  - Multi-step retrieval agent, question-evidence matching, confidence scoring, and strict citation grounding.
- [ ] **Phase 6: Questionnaire Prepopulation & Excel Export**
  - Writing grounded answers and citations back into original Excel template formats while preserving styles and formatting.
- [ ] **Phase 7: Cloud-Native Architecture & Containerization**
  - Docker containerization, asynchronous worker queues, S3 storage integration, and enterprise security hardening.
