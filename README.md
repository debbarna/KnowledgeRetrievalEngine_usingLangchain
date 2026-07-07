# Knowledge Retrieval Engine using FAISS and LangChain

A scalable Retrieval-Augmented Generation (RAG) engine that parses,
chunks, and vectorizes unstructured text into high-dimensional semantic
embeddings, then serves grounded question-answering over that corpus via
a FastAPI service backed by a FAISS similarity index.

## Architecture

```
                     ┌─────────────────────┐
  data/raw/*.txt ───▶│  Ingestion pipeline  │
                     │  (load + chunk)      │
                     └─────────┬───────────┘
                               ▼
                     ┌─────────────────────┐
                     │  OpenAI Embeddings   │
                     └─────────┬───────────┘
                               ▼
                     ┌─────────────────────┐
                     │  FAISS vector index  │◀── persisted to data/faiss_index
                     └─────────┬───────────┘
                               ▼
   User question ───▶ similarity_search_with_score ──▶ top-k chunks
                               │
                               ▼
                     ┌─────────────────────┐
                     │   ChatOpenAI (LLM)   │──▶ grounded answer + sources
                     └─────────────────────┘
```

## Features
- **Document ingestion**: loads raw `.txt` documents and splits them into
  overlapping chunks with `RecursiveCharacterTextSplitter`, respecting
  paragraph/sentence boundaries so retrieval context isn't cut mid-idea.
- **Semantic embeddings**: each chunk is vectorized with OpenAI's
  embedding models (`text-embedding-3-small` by default) into
  high-dimensional dense vectors.
- **FAISS vector index**: chunks are indexed with FAISS for fast
  approximate nearest-neighbor search, with the index persisted to disk
  so it doesn't need to be rebuilt on every restart.
- **Grounded generation**: retrieved chunks are passed to a chat model
  as context, with an explicit instruction to answer only from that
  context and cite sources — reducing hallucination compared to a
  model answering from parametric memory alone.
- **FastAPI service layer** exposing `/ingest`, `/query`, and `/search`
  endpoints, plus a `/health` check.
- **Dockerized** for one-command deployment.

## Project structure
```
rag-knowledge-engine/
├── app/
│   ├── main.py          # FastAPI app + endpoints
│   ├── config.py        # env-driven settings
│   ├── ingestion.py      # load + chunk documents
│   ├── vectorstore.py    # FAISS build/load/save
│   └── rag_chain.py      # retrieval + generation
├── scripts/
│   ├── build_index.py    # CLI: build the index
│   └── query.py          # CLI: ask a question
├── data/
│   └── raw/              # sample corpus (swap in your own docs)
├── tests/
│   └── test_ingestion.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Setup

### 1. Clone and configure
```bash
git clone https://github.com/<your-username>/rag-knowledge-engine.git
cd rag-knowledge-engine
cp .env.example .env
# then edit .env and add your OPENAI_API_KEY
```

### 2. Run locally
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/build_index.py        # builds the FAISS index from data/raw
uvicorn app.main:app --reload        # starts the API on http://localhost:8000
```

### 3. Run with Docker
```bash
docker compose up --build
```

## Usage

**Build/rebuild the index** (also available via `POST /ingest`):
```bash
python scripts/build_index.py
```

**Ask a question from the CLI:**
```bash
python scripts/query.py "How does FAISS speed up similarity search over large datasets?"
```

**Ask a question via the API:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between IVF and HNSW indexes?"}'
```

**Raw retrieval only (no generation, useful for evaluating retrieval quality):**
```bash
curl "http://localhost:8000/search?q=positional+encoding&k=3"
```

## Using your own documents
Drop any `.txt` files into `data/raw/` (or extend `app/ingestion.py` to
support PDFs/HTML with LangChain's document loaders) and re-run
`python scripts/build_index.py` or call `POST /ingest`.

## Configuration
All tunables are environment-driven (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `CHAT_MODEL` | `gpt-4o-mini` | OpenAI chat model for generation |
| `CHUNK_SIZE` | `800` | Target characters per chunk |
| `CHUNK_OVERLAP` | `120` | Overlap between consecutive chunks |
| `TOP_K` | `4` | Number of chunks retrieved per query |

## Testing
```bash
python tests/test_ingestion.py
```
(Ingestion/chunking tests run without an API key; embedding/generation
require `OPENAI_API_KEY` to be set.)

## License
MIT
