# Vectora

A hybrid embedding retrieval system with multi-stage ranking and evaluation.

Combines dense vector search (FAISS), sparse keyword search (BM25), Reciprocal Rank Fusion, and a cross-encoder reranker — the same retrieval architecture used by modern search systems like Perplexity, Vespa, and the retrieval layer of RAG pipelines.

## What it does

Given a query, Vectora:

1. Generates a 1024-dim embedding for the query
2. Retrieves the top-100 chunks by cosine similarity (FAISS)
3. Retrieves the top-100 chunks by BM25 keyword score
4. Fuses both ranked lists via Reciprocal Rank Fusion
5. (Optional) Reranks the fused list with a cross-encoder
6. Deduplicates by document and returns the top-N results

The system also includes an offline indexing pipeline, an evaluation harness (Recall@K, MRR), a FastAPI server with `/search`, `/ingest`, `/evaluate`, `/health` endpoints, and a single-page browser UI.

## Architecture

```
OFFLINE (runs once):
  raw documents → chunk → embed (dense) → FAISS index
                       ↓
                       └→ tokenize → BM25 index
                       ↓
                       └→ metadata.jsonl (chunk_id ↔ position)

ONLINE (per query):
  query → embed
       ↓
       ├→ FAISS top-K
       ├→ BM25 top-K
       ↓
       RRF fusion
       ↓
       cross-encoder rerank (optional)
       ↓
       dedupe by doc_id
       ↓
       top-N results
```

## Tech stack

- Python 3.11
- FAISS (IndexFlatIP for exact nearest-neighbor search)
- sentence-transformers (`BAAI/bge-large-en-v1.5` for embeddings)
- rank-bm25 (BM25Okapi)
- Cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- FastAPI + Uvicorn
- Pydantic v2 for request/response validation
- Vanilla HTML/CSS/JavaScript frontend (no framework)

## Quick start

### 1. Set up the virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Build the indexes (one-time, ~12 minutes)

```bash
python -m offline.pipeline
```

This downloads the BEIR/SciFact dataset (5,183 scientific abstracts), chunks the documents, generates embeddings, and builds the FAISS + BM25 indexes. Output goes to `data/processed/`.

### 3. Start the API server

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### 4. Use it

- **Browser UI**: http://127.0.0.1:8000/ui/
- **Interactive API docs**: http://127.0.0.1:8000/docs
- **Health check**: http://127.0.0.1:8000/health

Example search via curl:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"Does BRCA1 increase breast cancer risk?","top_n":5}'
```

### 5. Run the evaluation

```bash
python -m evaluation.evaluator
```

Computes Recall@K and MRR across four configurations (dense-only, sparse-only, hybrid, hybrid + rerank) on the SciFact test set.

## Evaluation results

Measured on the 300-query BEIR/SciFact test set:

| Configuration | R@1 | R@5 | R@10 | R@100 | MRR | Latency |
|---|---|---|---|---|---|---|
| Dense only (BGE-large) | 0.606 | 0.783 | 0.873 | 0.948 | 0.714 | 35 ms |
| Sparse only (BM25) | 0.515 | 0.735 | 0.767 | 0.874 | 0.630 | 18 ms |
| Hybrid (RRF) | **0.616** | **0.794** | 0.826 | **0.967** | **0.724** | < 1 ms |
| Hybrid + Rerank | 0.568 | 0.747 | **0.819** | 0.958 | 0.673 | 1400 ms |

Key findings:
- Hybrid retrieval beats either method alone on every metric except R@10
- The cross-encoder reranker available for this domain (MS MARCO-trained) underperforms hybrid alone on biomedical text — likely a domain mismatch. The system supports disabling it per query via the `rerank` flag.

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Returns `{status, num_chunks}` |
| POST | `/search` | Runs the full retrieval pipeline |
| POST | `/ingest` | Adds new documents to the live index |
| POST | `/evaluate` | Runs evaluation on the test set |
| GET | `/docs` | Interactive Swagger UI |
| GET | `/ui/` | Browser search interface |

See `/docs` for the full schema.

## Project structure

```
Vectora/
├── config.py              # All settings (paths, model names, top-K, thresholds)
├── requirements.txt
├── data/
│   ├── raw/               # Downloaded dataset (corpus, queries, qrels)
│   └── processed/         # Built indexes (faiss.index, bm25.pkl, metadata.jsonl)
├── offline/               # Index-building pipeline
│   ├── data_loader.py     # Downloads BEIR/SciFact from HuggingFace
│   ├── chunker.py         # Sliding-window chunking with overlap
│   ├── faiss_index.py     # Build + persist FAISS index
│   ├── bm25_index.py      # Build + persist BM25 index
│   └── pipeline.py        # Orchestrates all of the above
├── models/
│   └── embedder.py        # Wraps sentence-transformers
├── online/                # Query-time pipeline
│   ├── retriever.py       # Dense + sparse search
│   ├── fusion.py          # Reciprocal Rank Fusion
│   ├── reranker.py        # Cross-encoder reranking
│   └── search.py          # End-to-end orchestrator + dedupe
├── evaluation/
│   ├── metrics.py         # Recall@K + MRR
│   └── evaluator.py       # Runs all configs against the test set
├── api/
│   ├── schemas.py         # Pydantic request/response models
│   ├── ingest.py          # Incremental ingestion logic
│   └── main.py            # FastAPI app
└── frontend/
    └── index.html         # Single-page search UI
```

## Configuration

All settings live in `config.py`:

- `EMBEDDING_MODEL` / `EMBEDDING_DIM` — embedding model name and output dimension
- `RERANKER_MODEL` — cross-encoder model name
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — chunking window in tokens
- `DENSE_TOP_K` / `SPARSE_TOP_K` — candidates per retrieval stage
- `RERANK_TOP_N` — final result count
- `RRF_K` — Reciprocal Rank Fusion smoothing constant
- `DATASET_NAME` — BEIR dataset to download

Changing the embedding model or its dimension requires re-running the offline pipeline (FAISS is dimension-locked).

## Notes on the dataset

The default corpus is BEIR/SciFact: 5,183 scientific abstracts with 300 evaluation queries and ground-truth relevance labels. SciFact is small enough to run on a laptop but large enough to produce meaningful metric numbers.

To use a different dataset:
- Change `DATASET_NAME` in `config.py` to another BEIR dataset (e.g. `nfcorpus`, `fiqa`), OR
- Modify `offline/data_loader.py` to read from your own source (e.g. a folder of files)
- Delete `data/processed/*` and re-run `python -m offline.pipeline`

## Adding your own documents

The `/ingest` endpoint adds documents to the live index:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {"doc_id": "note_001", "title": "Optional", "text": "Document content..."}
    ]
  }'
```

The new documents become searchable immediately and persist to disk (survive server restart). Note: `/ingest` rebuilds the BM25 index from scratch since `rank_bm25` does not support incremental updates; this is acceptable at the current scale but would need to be rearchitected (e.g. switching to Elasticsearch) for a much larger corpus.

## Performance characteristics

- Offline pipeline (one-time): ~12 min on Apple Silicon CPU for 7,295 chunks at 1024-dim
- Query latency: ~30 ms (no rerank) / ~1.4 s (with cross-encoder rerank)
- Memory footprint at runtime: ~3 GB (embedding model + reranker + indexes)

The FAISS index is currently `IndexFlatIP` (brute-force exact search), which is fine at ~10K vectors. For scale beyond ~1M vectors, swap to `IndexIVFPQ` for approximate nearest-neighbor search with minimal quality loss.

## Known limitations

- BM25 index rebuilds fully on every `/ingest` (rank_bm25 has no incremental API)
- No concurrency lock on ingest; parallel writes could race
- IndexFlatIP is brute-force — would need an ANN index at large scale
- Cross-encoder reranker is general-domain (MS MARCO); biomedical-specific rerankers (e.g. MedCPT) would likely perform better on the default corpus
