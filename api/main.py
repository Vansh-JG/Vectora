"""
FastAPI server — exposes the search engine over HTTP.

ENDPOINTS:
  GET  /health     — liveness check + chunk count
  POST /search     — run the full retrieval pipeline on a query
  POST /ingest     — add new documents to the index (live, persisted)
  POST /evaluate   — run evaluation on the test set
  GET  /docs       — interactive Swagger UI (auto-generated)

ARCHITECTURE NOTES:
  - SearchEngine is loaded ONCE in the `lifespan` startup hook and
    held in app.state for all endpoints to share.
  - All endpoints are synchronous Python `def` — FastAPI runs them in
    a thread pool, so multiple requests can run concurrently. PyTorch
    and FAISS release the GIL during their heavy ops, which means this
    actually parallelizes well.
"""
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import DATA_RAW_DIR
from online.search import SearchEngine
from api.schemas import (
    SearchRequest, SearchResponse, SearchResultItem,
    IngestRequest, IngestResponse,
    EvaluateRequest, EvaluateResponse,
    HealthResponse,
)
from api.ingest import ingest_documents


# ── LIFESPAN: load models once at startup ──────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on server startup (before "yield") and shutdown (after "yield").
    We load the heavy SearchEngine here so the cost is paid once.
    """
    print("─── Starting Vectora API ───")
    app.state.engine = SearchEngine()
    print("─── API ready to serve requests ───")
    yield
    # Shutdown logic could go here (closing connections, etc.). Nothing to do.
    print("─── Vectora API shutting down ───")


app = FastAPI(
    title="Vectora",
    description="Hybrid retrieval with dense + sparse + reranking",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware — allow browsers to call this API from a different origin
# (e.g. a static HTML file opened with file:// or served from a different port).
# In production you'd restrict allow_origins to your actual frontend domain(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the static frontend at /ui — visit http://127.0.0.1:8000/ui/ in a browser.
_STATIC_DIR = Path(__file__).parent.parent / "frontend"
if _STATIC_DIR.exists():
    app.mount("/ui", StaticFiles(directory=_STATIC_DIR, html=True), name="ui")


# ── ROUTES ─────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Liveness check. Use this from a load balancer or monitoring system."""
    engine: SearchEngine = request.app.state.engine
    return HealthResponse(
        status="ok",
        num_chunks=len(engine.retriever.metadata),
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, request: Request) -> SearchResponse:
    """
    Run the full retrieval pipeline:
      1. dense_search top-K
      2. sparse_search top-K
      3. RRF fusion
      4. cross-encoder rerank (if req.rerank is True)
      5. return top_n

    FastAPI auto-parses the request body into a SearchRequest.
    If the body is invalid (missing query, top_n out of range), FastAPI
    returns 422 before our handler runs — no manual validation needed.
    """
    engine: SearchEngine = request.app.state.engine

    t0 = time.time()
    results = engine.search(req.query, top_n=req.top_n, rerank=req.rerank)
    latency_ms = (time.time() - t0) * 1000

    return SearchResponse(
        query=req.query,
        num_results=len(results),
        latency_ms=round(latency_ms, 1),
        results=[
            SearchResultItem(
                chunk_id=r.chunk_id,
                doc_id=r.doc_id,
                text=r.text,
                rerank_score=r.rerank_score,
                final_rank=r.final_rank,
                rrf_score=r.rrf_score,
                dense_rank=r.dense_rank,
                sparse_rank=r.sparse_rank,
            )
            for r in results
        ],
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest, request: Request) -> IngestResponse:
    """
    Add new documents to the index (live, immediately searchable).

    SIDE EFFECTS:
      - Mutates the in-memory FAISS/BM25/metadata (new docs searchable NOW)
      - Persists all three to disk (survives server restart)
      - SLOW: BM25 rebuilds from scratch (see api/ingest.py docstring)

    Use sparingly. For batch ingestion, you'd queue these and rebuild once.
    """
    engine: SearchEngine = request.app.state.engine

    # Pydantic models → plain dicts for our pipeline functions.
    # model_dump() is Pydantic v2's equivalent of v1's .dict().
    docs = [d.model_dump() for d in req.documents]

    summary = ingest_documents(engine.retriever, docs)
    return IngestResponse(**summary)


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest, request: Request) -> EvaluateResponse:
    """
    Run evaluation on the SciFact test set.

    WARNING: With rerank=True and no max_queries limit, this blocks the
    server for ~5+ minutes. In production you'd run this as a background
    task. For learning, we run synchronously and let you set max_queries
    for faster turnaround.
    """
    engine: SearchEngine = request.app.state.engine

    # We import here (not at top) to avoid a circular import — evaluator
    # imports from online.* which we already have via engine.
    from evaluation.evaluator import load_queries, load_qrels
    from evaluation.metrics import evaluate as compute_metrics, chunks_to_doc_ranking
    from online.fusion import reciprocal_rank_fusion

    all_queries = load_queries(DATA_RAW_DIR / "queries.jsonl")
    qrels = load_qrels(DATA_RAW_DIR / "qrels_test.jsonl")
    test_queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}

    # Optionally subsample for faster evaluation.
    if req.max_queries is not None:
        # dict slicing — take first N items.
        items = list(test_queries.items())[: req.max_queries]
        test_queries = dict(items)
        qrels = {qid: qrels[qid] for qid in test_queries}

    t0 = time.time()
    per_query_results: dict[str, list[str]] = {}

    for qid, query in test_queries.items():
        results = engine.search(query, top_n=100, rerank=req.rerank)
        per_query_results[qid] = chunks_to_doc_ranking([r.doc_id for r in results])

    metrics = compute_metrics(per_query_results, qrels, k_values=(1, 5, 10, 100))
    # Strip num_queries (it's an int, not a metric we want in the "metrics" dict)
    num_queries = int(metrics.pop("num_queries", 0))

    return EvaluateResponse(
        num_queries=num_queries,
        metrics={k: round(v, 4) for k, v in metrics.items()},
        elapsed_seconds=round(time.time() - t0, 2),
    )


# ── Direct-run entry point ─────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    # uvicorn is the ASGI server that runs FastAPI.
    # host="0.0.0.0" makes it reachable from your local network (not just localhost).
    # port=8000 is the conventional dev port.
    # reload=False because models take seconds to load and auto-reload would be painful.
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
