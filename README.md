# RAG System for Hebrew Insurance Document Q&A

A complete RAG (Retrieval-Augmented Generation) system for answering natural language questions in Hebrew based on an insurance service document (כתב שירות רפואה משלימה).

## Overview

This system uses:

- **Semantic Search** with multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`)
- **FAISS** for efficient vector similarity search
- **OpenAI GPT-4o-mini** for answer generation
- **Hebrew language support** with RTL text handling

## Requirements

- Python 3.10+
- OpenAI API key
- ~500MB disk space for models and cache

## Installation

### 1. Clone or navigate to the project directory

```bash
cd /Users/simonbellilty/VSproject/nogamy-LLM
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

**On macOS/Linux:**

```bash
source .venv/bin/activate
```

**On Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This will install:

- `faiss-cpu` - Vector similarity search
- `sentence-transformers` - Multilingual embeddings
- `openai` - LLM API client
- `pypdf` & `pdfplumber` - PDF text extraction
- `rich` - Beautiful CLI output
- `pytest` - Testing framework
- `python-dotenv` - Environment variable management

### 5. Set up API key

Create or edit `.env.local` in the project root:

```bash
OPENAI_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your actual OpenAI API key.

## Usage

### Part A: Interactive CLI

Start the interactive Q&A system:

```bash
python src/main.py
```

### Part B: Web API Service

The system includes a complete FastAPI web service that exposes the RAG functionality as a REST API.

**Start the server:**

```bash
python src/server.py
```

The API will be available at `http://localhost:8000`

**API Endpoints:**

| Method | Endpoint         | Description                                     |
| ------ | ---------------- | ----------------------------------------------- |
| `POST` | `/load_document` | Load a PDF document and initialize RAG pipeline |
| `POST` | `/ask`           | Ask a question about the loaded document        |
| `GET`  | `/result/{id}`   | Retrieve stored question and answer by ID       |
| `GET`  | `/health`        | Health check endpoint                           |
| `GET`  | `/`              | API information and available endpoints         |

**Interactive API Documentation:**

Once the server is running, access the interactive documentation:

- **Swagger UI**: `http://localhost:8000/docs` (recommended)
- **ReDoc**: `http://localhost:8000/redoc`

**Example API Usage:**

```bash
# 1. Load document (initializes RAG pipeline)
curl -X POST "http://localhost:8000/load_document" \
  -H "Content-Type: application/json" \
  -d '{"id": "123", "filename": "כתב שירות רפואה משלימה.pdf"}'

# Response: {"status":"loaded","id":"123"}

# 2. Ask a question
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"id": "123", "input": "כמה טיפולים מכוסים?"}'

# Response: {"id":"123","question":"כמה טיפולים מכוסים?","answer":"המנוי יהיה זכאי ל-20 טיפולים..."}

# 3. Get result (retrieve stored Q&A)
curl -X GET "http://localhost:8000/result/123"

# Response: {"id":"123","question":"כמה טיפולים מכוסים?","answer":"המנוי יהיה זכאי ל-20 טיפולים..."}
```

**Features:**

- ✅ Lazy initialization (pipeline loads only when `/load_document` is called)
- ✅ Multiple document support (different IDs for different documents)
- ✅ Conversation storage (questions and answers saved by ID)
- ✅ Comprehensive error handling (404, 400, 500 with clear messages)
- ✅ Thread-safe (handles concurrent requests)
- ✅ Same RAG logic as Part A (no code duplication)

**For detailed API documentation**, see `חלק_ב_תיאור_הפתרון.md` (Hebrew).

You'll see:

```
Initializing RAG pipeline...
✓ Pipeline initialized successfully!

RAG System Ready!
Enter questions in Hebrew (or 'quit' to exit)

שאלה:
```

### Example Questions

Try these questions (in Hebrew):

- `כמה טיפולים מכוסים?` (How many treatments are covered?)
- `כמה יעלה לי ביטוח טיפולי אקופונקטורה?` (How much will acupuncture insurance cost me?)
- `ממתי ניתן לקבל החזר על הטיפול באקופונקטורה?` (From when can I get reimbursement for acupuncture treatment?)
- `האם מקבלים החזר מלא על הטיפולים?` (Do we get full reimbursement for treatments?)

### Exiting

Type `quit`, `exit`, or `יציאה` to exit the program.

## Testing

### Run all tests

```bash
python tests/test_rag.py
```

Or using pytest:

```bash
pytest tests/test_rag.py
```

### Test Coverage

The test suite includes:

1. **Pipeline Initialization** - Verifies the system loads correctly
2. **Basic RAG Functionality** - QA tests for key numbers and out-of-scope detection
3. **Questions with Answers** - Tests questions that should have answers in the document
4. **Out-of-Document Questions** - Verifies the system correctly rejects questions outside the document scope

### Expected Test Results

```
============================================================
RAG System Tests
============================================================
✓ Pipeline initialization: PASSED
✓ Test: '20' found in answer about treatments
✓ Test: Out-of-scope question correctly rejected
✓ 'כמה טיפולים מכוסים?': PASSED
...
============================================================
Test Summary
============================================================
Initialization: PASSED
Basic RAG functionality: PASSED
Questions with answers: PASSED
Out-of-document questions: PASSED

Overall: ALL TESTS PASSED
```

## Project Structure

```
nogamy-LLM/
│
├── data/
│   └── כתב שירות רפואה משלימה.pdf    # Source document
│
├── src/
│   ├── __init__.py
│   ├── config.py              # Centralized hyperparameters
│   ├── embeddings.py           # Embedding model wrapper
│   ├── retrieval.py            # FAISS retrieval system
│   ├── llm.py                  # OpenAI LLM wrapper
│   ├── rag_pipeline.py         # Main RAG pipeline
│   ├── evaluation.py           # Evaluation metrics
│   ├── main.py                 # CLI entry point (Part A)
│   ├── api.py                  # FastAPI endpoints (Part B)
│   └── server.py               # Uvicorn server launcher (Part B)
│
├── tests/
│   ├── __init__.py
│   └── test_rag.py             # Functional tests
│
├── .cache/                      # Cached embeddings and indices (included in git for quick setup)
├── .env.local                   # API keys (not in git)
├── .venv/                       # Virtual environment (not in git)
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── חלק_א_תיאור_הפתרון.md      # Part A solution description (Hebrew)
└── חלק_ב_תיאור_הפתרון.md      # Part B solution description (Hebrew)
```

## Configuration

Hyperparameters are centralized in `src/config.py`:

- `CHUNK_SIZE = 300` - Optimal chunk size for Hebrew documents
- `CHUNK_OVERLAP = 80` - Overlap to prevent sentence cutting
- `TOP_K = 8` - Number of chunks to retrieve
- `THRESHOLD = 0.32` - Similarity threshold for relevance
- `LLM_MODEL = "gpt-4o-mini"` - OpenAI model
- `LLM_TEMPERATURE = 0.1` - Low temperature for deterministic answers

## How It Works

1. **PDF Loading**: Extracts text from the PDF using `pypdf` (main text) and `pdfplumber` (tables)
2. **Text Cleaning**: Removes repetitive headers/footers and normalizes whitespace
3. **Chunking**: Splits document into 300-word chunks with 80-word overlap
4. **Embedding**: Creates semantic embeddings using multilingual Sentence Transformers
5. **Indexing**: Builds FAISS index for fast similarity search
6. **Retrieval**: Finds top-k most relevant chunks for each question
7. **Generation**: Uses GPT-4o-mini to generate answers based on retrieved context
8. **Safety Checks**: Multiple mechanisms prevent hallucinations

## Caching

The system automatically caches:

- Embeddings (`.cache/embeddings_*.npy`)
- FAISS index (`.cache/faiss_index_*.index`)
- Chunks (`.cache/chunks_*.pkl`)

Cache is invalidated when:

- PDF file changes
- Chunking parameters change
- Retrieval parameters change

**Note:** Cache files are included in the repository, so the first run is fast (~10 seconds). If you need to regenerate the cache, delete the `.cache/` directory and run the pipeline again.

## Troubleshooting

### "OPENAI_API_KEY not found"

- Make sure `.env.local` exists in the project root
- Verify the API key is set correctly: `OPENAI_API_KEY=sk-...`

### "PDF not found"

- Ensure `data/כתב שירות רפואה משלימה.pdf` exists
- Check the file path is correct

### Import errors

- Make sure virtual environment is activated: `source .venv/bin/activate`
- Reinstall dependencies: `pip install -r requirements.txt`

### Low quality answers

- Check that the PDF was extracted correctly
- Verify embeddings are being generated (check `.cache/` directory)
- Try adjusting `THRESHOLD` in `src/config.py` (lower = more permissive)

## Performance

- **First run**: ~10 seconds (using cached embeddings from git)
- **Subsequent runs**: ~2-5 seconds (using cache)
- **Query time**: ~1-3 seconds per question
- **API startup**: Instant (lazy initialization when `/load_document` is called)

## Documentation

For detailed technical documentation in Hebrew, see:

- `חלק_א_תיאור_הפתרון.md` - Part A: Complete RAG solution description
- `חלק_ב_תיאור_הפתרון.md` - Part B: FastAPI web service architecture and implementation

## License

This project is for educational/academic purposes.

## Author

Developed as part of an LLM engineering assignment.
