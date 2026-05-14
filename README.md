# Legal RAG System — Pearson Specter Litt

An internal workflow that ingests messy legal documents, extracts usable information, performs grounded retrieval, generates draft outputs, and improves over time from operator edits.

Built as an AI Engineer take-home assessment submission.

---

## Live Demo

Start the server and open:
```
http://localhost:8000        → Full UI (dashboard, upload, draft, patterns)
http://localhost:8000/docs  → Swagger API explorer
```

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/rakibulnishat/legal-rag-system-psl.git
cd legal-rag-system-psl

# 2. Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install Tesseract OCR (for scanned PDF support)
# Windows: https://github.com/UB-Mannheim/tesseract/wiki
# Ubuntu: sudo apt install tesseract-ocr

# 5. Configure environment
copy .env.example .env       # Windows
cp .env.example .env         # Mac/Linux

# Edit .env and add your API key (Groq, OpenAI, or any OpenAI-compatible API)

# 6. Run tests (no API key needed for layers 1, 2, 4)
python tests/test_pipeline.py

# 7. Start the server
python main.py
```

---

## Environment Configuration

Copy `.env.example` to `.env` and fill in your values:

```env
# API Configuration (OpenAI-compatible — works with Groq, OpenAI, xAI, Gemini)
GROK_API_KEY=your_api_key_here
GROK_BASE_URL=https://api.groq.com/openai/v1
GROK_MODEL=llama-3.3-70b-versatile

# Free API options:
# Groq (recommended): https://console.groq.com — model: llama-3.3-70b-versatile
# OpenRouter: https://openrouter.ai — model: meta-llama/llama-3.3-70b-instruct:free

# Storage paths (defaults work out of the box)
DATA_DIR=./data
DOCS_DIR=./data/docs
EXTRACTED_DIR=./data/extracted
FAISS_INDEX_DIR=./data/faiss_index
EDIT_DB_PATH=./data/edits.db

# Retrieval settings
EMBEDDING_MODEL=all-MiniLM-L6-v2
TOP_K_CHUNKS=5
CHUNK_SIZE=512
CHUNK_OVERLAP=50
```

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│  Layer 1 — Document Processing (25 pts)             │
│  pdfplumber (digital PDF) + pytesseract (scanned)   │
│  Image pre-processing → clean text + metadata JSON  │
│  Sliding window chunker (512 words, 50 overlap)     │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│  Layer 2 — Retrieval / RAG (25 pts)                 │
│  sentence-transformers → FAISS IndexFlatIP          │
│  Offline fallback: TF-IDF + SVD (scikit-learn)      │
│  Top-K ranked chunks + source references            │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│  Layer 3 — Draft Generation (10 pts)                │
│  OpenAI-compatible API (Groq/llama-3.3-70b)         │
│  Grounded prompt + retrieved evidence               │
│  Structured draft with [doc::chunk] citations       │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│  Layer 4 — Improvement from Operator Edits (25 pts) │
│  Diff computation → LLM pattern extraction          │
│  SQLite edit store → few-shot injection             │
│  Future drafts automatically apply learned patterns │
└─────────────────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│  FastAPI Backend + Web UI                           │
│  9 REST endpoints + full browser interface          │
│  Swagger UI at /docs                                │
└─────────────────────────────────────────────────────┘
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System health + index stats |
| POST | `/upload` | Upload and process a document |
| GET | `/documents` | List all processed documents |
| GET | `/documents/{doc_id}` | Full extraction result |
| GET | `/retrieve?query=...` | Inspect retrieved evidence chunks |
| GET | `/index/stats` | FAISS index statistics |
| POST | `/draft` | Generate a grounded draft |
| GET | `/draft/{draft_id}` | Retrieve a past draft |
| POST | `/edit` | Submit operator edit → learn patterns |
| GET | `/patterns` | List all learned edit patterns |

### Example: Upload a document
```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@samples/hartwell_v_nexgen.txt"
```

### Example: Generate a draft
```bash
curl -X POST http://localhost:8000/draft \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Summarise the breach of contract allegations and damages claimed",
    "draft_type": "fact_summary",
    "use_edit_patterns": true
  }'
```

### Example: Submit operator edit
```bash
curl -X POST http://localhost:8000/edit \
  -H "Content-Type: application/json" \
  -d '{
    "draft_id": "<draft_id from /draft response>",
    "edited_text": "## CASE FACT SUMMARY\n**Parties (Plaintiff / Defendant):** ..."
  }'
```

### Example: Check learned patterns
```bash
curl http://localhost:8000/patterns
```

---

## Draft Types

| Type | Description |
|------|-------------|
| `fact_summary` | Case fact summary — parties, dates, key facts, outstanding issues |
| `internal_memo` | Internal memo — findings, analysis, recommended next steps |
| `notice_summary` | Notice summary — requirements, deadlines, consequences |
| `checklist` | Document checklist — items present/missing with citations |

---

## Document Support

| Format | Extraction Method |
|--------|------------------|
| Digital PDF | pdfplumber direct text extraction |
| Scanned PDF | pytesseract OCR at 300 DPI with contrast enhancement |
| Image (PNG/JPG/TIFF/BMP) | pytesseract OCR with image pre-processing |
| Plain text / Markdown | Direct read with unicode normalisation |

Mixed documents (some digital pages, some scanned) are handled automatically on a per-page basis.

---

## Project Structure

```
legal-rag-system-psl/
├── main.py                         # FastAPI entry point + UI serving
├── requirements.txt
├── .env.example                    # Environment template
├── app/
│   ├── config.py                   # Environment config loader
│   ├── api/
│   │   └── routes.py               # All 9 FastAPI endpoints
│   └── core/
│       ├── document_processor.py   # Layer 1: OCR, extraction, chunking
│       ├── retriever.py            # Layer 2: FAISS, embeddings, retrieval
│       ├── draft_generator.py      # Layer 3: grounded draft generation
│       └── edit_store.py           # Layer 4: diff, patterns, SQLite
├── static/
│   └── index.html                  # Full web UI
├── data/
│   ├── docs/                       # Uploaded source documents
│   ├── extracted/                  # JSON extraction results
│   ├── faiss_index/                # FAISS vector index + chunk metadata
│   └── edits.db                    # SQLite: drafts, edits, patterns
├── samples/
│   ├── hartwell_v_nexgen.txt       # Sample: contract dispute
│   └── meridian_voss_notice.txt    # Sample: employment notice
└── tests/
    └── test_pipeline.py            # 22 automated tests (layers 1, 2, 4)
```

---

## Sample Inputs and Outputs

### Sample Input 1 — Contract Dispute
`samples/hartwell_v_nexgen.txt` — Hartwell Industries LLC v. NexGen Logistics Partners Inc.
- Case No. 2024-CV-00892
- Breach of Master Services Agreement
- $624,500 damages claimed

### Sample Input 2 — Employment Notice
`samples/meridian_voss_notice.txt` — Meridian BioSolutions Inc. v. Dr. Elaine Voss
- Formal notice of termination
- Non-compete and confidentiality enforcement
- Cease and desist demand

### Sample Output — Case Fact Summary
```
## Case Fact Summary
**Parties (Plaintiff / Defendant):** Hartwell Industries LLC (Plaintiff) v.
NexGen Logistics Partners Inc. (Defendant)

**Key Dates:** June 1, 2023 (MSA executed); January 22, 2024
(Formal Notice of Breach); March 14, 2024 (Complaint filed)

**Core Facts:**
1. NexGen failed to deliver 47 of 83 scheduled shipments within the
   48-hour window, resulting in $312,000 in customer penalties
   [hartwell_v_nexgen::chunk0]
2. A January 2024 warehouse audit revealed a discrepancy of 1,840 units
   of Hartwell's SKU-7741 product line, valued at $184,000
   [hartwell_v_nexgen::chunk0]
3. NexGen failed to report the inventory discrepancy as required by
   Clause 8.2 of the Agreement [hartwell_v_nexgen::chunk0]

**Outstanding Issues:** Force majeure defence (port strike, extreme
weather) not yet evaluated. Inventory discrepancy attribution unclear.

**Case Number:** 2024-CV-00892
**Total Damages Claimed:** $624,500
```

---

## Assumptions and Tradeoffs

### API provider
The system uses any OpenAI-compatible API. Built and tested with **Groq (llama-3.3-70b-versatile)** which is free. Can switch to OpenAI, xAI Grok, or Gemini by changing three `.env` values — no code changes needed.

### Embedding model
**Default:** `all-MiniLM-L6-v2` via sentence-transformers (~80MB, downloads on first run).
**Offline fallback:** TF-IDF + SVD (LSA) via scikit-learn — zero network dependency, works well for keyword-heavy legal text. System detects automatically which is available.

### Chunking strategy
Word-based sliding window (512 words, 50-word overlap). Legal documents have long dense paragraphs so word-count chunking is more stable than token-count without a tokenizer. For production: token-based chunking aligned to the LLM context window.

### FAISS index
`IndexFlatIP` (exact inner product after L2 normalisation = cosine similarity). Exact search is correct at legal document scale. For very large corpora: swap to `IndexIVFFlat` or `IndexHNSWFlat`.

### Edit pattern extraction
The LLM identifies reusable patterns from operator diffs. Pattern retrieval uses keyword overlap scoring for speed. For production: embed patterns and use semantic similarity retrieval.

### Grounding enforcement
System prompts explicitly require citations on every claim and mandate flagging of missing information. Zero hallucination cannot be guaranteed — human review remains essential. Citations make every claim verifiable against source material.

### Storage
SQLite for single-instance deployment. For multi-user production: PostgreSQL.

---

## Evaluation

### Layer 1 — Document Processing
- Automated: `python tests/test_pipeline.py` — 22 tests covering extraction, metadata, chunking
- Manual: inspect `data/extracted/*.json` — compare `clean_text` against source

### Layer 2 — Retrieval
- Automated: top-result doc_id assertions in test suite
- Manual: `GET /retrieve?query=your+query` — verify chunk relevance and scores

### Layer 3 — Draft Quality
- Manual: verify every `[doc_id::chunkN]` citation is traceable to source text
- Check: does the draft flag missing information rather than hallucinate?

### Layer 4 — Improvement Loop
1. Generate a draft → note `draft_id`
2. Edit the draft via UI → click "Submit Edit — Teach the System"
3. Generate another draft with same query
4. Verify `patterns_applied > 0` in response
5. Check `GET /patterns` to inspect what was learned

---

## Running Tests

```bash
# Activate venv first
venv\Scripts\activate   # Windows
source venv/bin/activate  # Mac/Linux

# Run all tests
python tests/test_pipeline.py
```

Expected output:
```
  ✓  Sample documents exist
  ✓  Doc1 processed successfully
  ✓  Doc1 has clean_text
  ✓  FAISS index built
  ✓  Retrieval returns results
  ✓  Top result from correct doc
  ✓  Diff computed
  ...
  ALL TESTS PASSED
```

Layer 3 (LLM API) is tested via the `/draft` endpoint — requires API key.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI + Uvicorn |
| PDF extraction | pdfplumber |
| OCR | pytesseract + Tesseract 5.x |
| Image processing | Pillow |
| Embeddings | sentence-transformers / TF-IDF + SVD |
| Vector store | FAISS (faiss-cpu) |
| LLM | Any OpenAI-compatible API (Groq/llama-3.3-70b) |
| Edit store | SQLite |
| Frontend | Vanilla HTML/CSS/JS |
