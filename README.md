# Legal RAG System v2 — Pearson Specter Litt

An internal workflow that ingests messy legal documents, extracts usable information, performs grounded retrieval, generates draft outputs, and improves over time from operator edits.

**v2 updates based on reviewer feedback:**
- SQLAlchemy ORM replaces raw SQL
- Qdrant vector database replaces FAISS + custom TF-IDF
- Smart legal-aware chunking replaces word-count splitting
- Edit conflict detection and edge case handling

---

## Live Demo

Start the server and open:
```
http://localhost:8000        → Full Web UI
http://localhost:8000/docs  → Swagger API Explorer
```

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/rakibulnishat/legal-rag-v2.git
cd legal-rag-v2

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
# Ubuntu:  sudo apt install tesseract-ocr

# 5. Configure environment
copy .env.example .env    # Windows
cp .env.example .env      # Mac/Linux
# Edit .env and add your API key

# 6. Run tests (no API key needed for layers 1, 2, 4)
python tests/test_pipeline.py

# 7. Start the server
python main.py
```

---

## Environment Configuration

Copy `.env.example` to `.env`:

```env
# API — works with Groq, OpenAI, xAI, Gemini (any OpenAI-compatible)
GROK_API_KEY=your_api_key_here
GROK_BASE_URL=https://api.groq.com/openai/v1
GROK_MODEL=llama-3.3-70b-versatile

# Free option: Groq — https://console.groq.com

# Storage
DATA_DIR=./data
DOCS_DIR=./data/docs
EXTRACTED_DIR=./data/extracted
FAISS_INDEX_DIR=./data/faiss_index
EDIT_DB_PATH=./data/edits.db

# Retrieval
EMBEDDING_MODEL=all-MiniLM-L6-v2
TOP_K_CHUNKS=5
CHUNK_SIZE=512
CHUNK_OVERLAP=50
```

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│  Layer 1 — Document Processing                      │
│  pdfplumber (digital) + pytesseract (scanned)       │
│  Smart legal chunker — splits by Article/Section    │
│  then paragraph, word-count only as last resort     │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│  Layer 2 — Retrieval (Qdrant)                       │
│  sentence-transformers → Qdrant vector store        │
│  Persistent local storage, ready for Docker/cloud   │
│  Top-K ranked chunks with source references         │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│  Layer 3 — Draft Generation                         │
│  OpenAI-compatible API (Groq/llama-3.3-70b)         │
│  Grounded prompt + retrieved evidence               │
│  Structured draft with [doc::chunk] citations       │
└────────────────────┬────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│  Layer 4 — Improvement from Operator Edits          │
│  SQLAlchemy ORM — typed models, no raw SQL          │
│  Diff → LLM pattern extraction → SQLite             │
│  Conflict detection + edge case handling            │
│  Few-shot injection into future prompts             │
└─────────────────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────┐
│  FastAPI Backend + Custom Web UI                    │
│  9 REST endpoints + full browser interface          │
│  Dashboard, Upload, Draft, Edit, Patterns           │
└─────────────────────────────────────────────────────┘
```

---

## What's New in v2

### 1. SQLAlchemy ORM (edit_store.py)

**Before (v1):**
```python
conn.execute("INSERT INTO drafts (draft_id, draft_type ...) VALUES (?, ?, ...)", (...))
```

**After (v2):**
```python
class Draft(Base):
    __tablename__ = "drafts"
    draft_id   = Column(String, primary_key=True)
    draft_type = Column(String, nullable=False)
    query      = Column(Text, nullable=False)
    ...

draft = Draft(draft_id=draft_id, draft_type=..., query=...)
session.add(draft)
session.commit()
```

Benefits: typed models, relationships, no SQL injection risk, easy to migrate to PostgreSQL.

---

### 2. Qdrant replaces FAISS + TF-IDF (retriever.py)

**Before (v1):**
- FAISS IndexFlatIP with manual pickle serialisation
- Custom TF-IDF + SVD fallback with separate vectorizer management
- Complex dual-backend maintenance

**After (v2):**
- Qdrant with persistent local storage
- Single clean API for all vector operations
- Built-in hybrid search capability
- Ready to move to Docker with one config change:

```python
# Dev (current) — local persistent storage
client = QdrantClient(path="./data/faiss_index/qdrant_storage")

# Production — Docker
client = QdrantClient(host="localhost", port=6333)

# Cloud
client = QdrantClient(url="https://your-cluster.qdrant.io", api_key="...")
```

---

### 3. Smart Legal Chunking (legal_chunker.py)

**Before (v1):** Word-count sliding window only — could cut mid-clause

**After (v2):** Three-tier priority system:

```
Priority 1: Split by legal section headers
  → ARTICLE I, ## Section Title, 1. NUMBERED CLAUSE
  → WHEREAS, NOW THEREFORE, IN WITNESS WHEREOF

Priority 2: Split by paragraphs within sections
  → Double newline boundaries
  → Numbered list items as separate chunks

Priority 3: Word-count fallback
  → Only used when a single paragraph exceeds chunk_size
  → Never used when paragraph structure exists
```

Result: clauses stay together, context is preserved, citations are more precise.

---

### 4. Edit Conflict Detection & Edge Cases (edit_store.py)

**Four edge cases now handled:**

| Case | Detection | Response |
|------|-----------|----------|
| No changes | `original == edited` | Skip with reason |
| Trivial edit | Whitespace/punctuation only | Skip with reason |
| Duplicate edit | Same draft edited twice | Warn + proceed |
| Conflicting patterns | Contradicts existing rule | Flag conflict |

**Conflict detection example:**
```json
{
  "conflicts": [
    {
      "new_pattern": "Always include case number in header",
      "conflicting_with": "Never add case number to summary headers",
      "resolution": "New pattern takes precedence — review manually"
    }
  ]
}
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
| GET | `/index/stats` | Qdrant index statistics |
| POST | `/draft` | Generate a grounded draft |
| GET | `/draft/{draft_id}` | Retrieve a past draft |
| POST | `/edit` | Submit operator edit → learn patterns |
| GET | `/patterns` | List all learned edit patterns |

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
| Digital PDF | pdfplumber direct extraction |
| Scanned PDF | pytesseract OCR at 300 DPI + contrast enhancement |
| Image (PNG/JPG/TIFF) | pytesseract OCR with pre-processing |
| Plain text / Markdown | Direct read with unicode normalisation |

---

## Project Structure

```
legal-rag-v2/
├── main.py                         # FastAPI entry point + UI serving
├── requirements.txt
├── .env.example
├── app/
│   ├── config.py                   # Environment config
│   ├── api/
│   │   └── routes.py               # All 9 FastAPI endpoints
│   └── core/
│       ├── document_processor.py   # Layer 1: OCR, extraction
│       ├── legal_chunker.py        # Layer 1: Smart legal chunking (NEW)
│       ├── retriever.py            # Layer 2: Qdrant vector search (UPDATED)
│       ├── draft_generator.py      # Layer 3: Grounded draft generation
│       └── edit_store.py           # Layer 4: SQLAlchemy ORM + conflict detection (UPDATED)
├── static/
│   └── index.html                  # Full web UI
├── data/
│   ├── docs/                       # Uploaded source documents
│   ├── extracted/                  # JSON extraction results
│   ├── faiss_index/
│   │   └── qdrant_storage/         # Qdrant persistent index (NEW)
│   └── edits.db                    # SQLite via SQLAlchemy
├── samples/
│   ├── hartwell_v_nexgen.txt       # Sample: contract dispute
│   └── meridian_voss_notice.txt    # Sample: employment notice
└── tests/
    └── test_pipeline.py            # Automated tests
```

---

## Sample Output

### Input: `hartwell_v_nexgen.txt`
Query: *"Summarise the breach of contract allegations and damages claimed"*
Draft Type: Case Fact Summary

```
## Case Fact Summary
**Parties:** Hartwell Industries LLC (Plaintiff) v.
NexGen Logistics Partners Inc. (Defendant)

**Key Dates:** June 1, 2023 (MSA executed); January 22, 2024
(Formal Notice of Breach); March 14, 2024 (Complaint filed)

**Core Facts:**
1. NexGen failed to deliver 47 of 83 scheduled shipments within the
   48-hour window, resulting in $312,000 in customer penalties
   [hartwell_v_nexgen::chunk0]
2. A January 2024 warehouse audit revealed a discrepancy of 1,840
   units of SKU-7741 valued at $184,000 [hartwell_v_nexgen::chunk1]
3. NexGen breached Clause 8.2 by failing to report the inventory
   discrepancy [hartwell_v_nexgen::chunk2]

**Outstanding Issues:** Force majeure defence not yet evaluated.
**Case Number:** 2024-CV-00892
**Total Damages Claimed:** $624,500
```

---

## Assumptions and Tradeoffs

### Qdrant storage
Using local persistent storage (path-based) for development. Switch to Docker with `QdrantClient(host="localhost", port=6333)` for production. No code changes needed — only the client initialisation line.

### Smart chunking
Section-aware chunking dramatically improves retrieval precision for legal documents because clauses and articles stay intact. The word-count fallback exists only for edge cases like continuous unformatted text.

### SQLAlchemy + SQLite
SQLAlchemy ORM is database-agnostic — switching to PostgreSQL for multi-user production requires changing one connection string. All queries, relationships, and models stay identical.

### Conflict detection
Heuristic-based (keyword overlap + positive/negative signal words). Works well for clear contradictions. For production, embedding-based similarity would catch subtler conflicts.

### Embedding model
`all-MiniLM-L6-v2` via sentence-transformers. Downloads ~80MB on first run. Offline fallback via TF-IDF + SVD (scikit-learn) with no network dependency.

---

## Evaluation

### Layer 1 — Document Processing
```bash
python tests/test_pipeline.py
```
Verifies extraction, metadata, smart chunking, section detection.

### Layer 2 — Retrieval
```bash
curl "http://localhost:8000/retrieve?query=breach+of+contract&top_k=5"
```
Inspect returned chunks, scores, and source references.

### Layer 3 — Draft Quality
- Every `[doc_id::chunkN]` citation should be traceable to source text
- Draft should flag missing info rather than hallucinate

### Layer 4 — Improvement Loop
1. Generate draft → get `draft_id`
2. Edit via UI → Submit Edit
3. Check `GET /patterns` — new patterns should appear
4. Generate same query again — `patterns_applied > 0`
5. Check response for `conflicts` array if contradictory edits exist

---

## Tech Stack

| Component | v1 | v2 |
|-----------|----|----|
| Vector store | FAISS + custom TF-IDF | **Qdrant** |
| ORM | Raw SQL | **SQLAlchemy** |
| Chunking | Word-count only | **Legal-aware (section/paragraph)** |
| Edit handling | Basic | **Conflict detection + edge cases** |
| PDF extraction | pdfplumber | pdfplumber (unchanged) |
| OCR | pytesseract | pytesseract (unchanged) |
| LLM API | OpenAI-compatible | OpenAI-compatible (unchanged) |
| Backend | FastAPI | FastAPI (unchanged) |
| Frontend | Custom HTML/CSS/JS | Custom HTML/CSS/JS (unchanged) |
