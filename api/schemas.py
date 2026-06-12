"""
Pydantic request/response models for the API.

WHY pydantic?
  Two big wins:
    1. Validation — FastAPI checks incoming JSON against these schemas
       before our handler even runs. Malformed input → 422 error
       with a helpful message, no manual `if not isinstance(...)` checks.
    2. Documentation — FastAPI auto-generates an interactive Swagger UI
       at /docs from these models. Free API documentation.

  Every field with a type annotation becomes part of the contract.
  Defaults make fields optional; required fields have no default.
"""
from pydantic import BaseModel, Field


# ── SEARCH ─────────────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The search query")
    top_n: int = Field(10, ge=1, le=100, description="Number of results to return")
    rerank: bool = Field(True, description="Whether to apply cross-encoder reranking")
    # ge=1, le=100 enforces 1 <= top_n <= 100 (ge = greater-or-equal, le = less-or-equal)


class SearchResultItem(BaseModel):
    """One result from /search. Mirrors our RerankedResult dataclass."""
    chunk_id: str
    doc_id: str
    text: str
    rerank_score: float
    final_rank: int
    rrf_score: float
    dense_rank: int | None
    sparse_rank: int | None


class SearchResponse(BaseModel):
    query: str
    num_results: int
    latency_ms: float
    results: list[SearchResultItem]


# ── INGEST ─────────────────────────────────────────────────────────────────
class IngestDocument(BaseModel):
    """One document submitted to /ingest."""
    doc_id: str = Field(..., min_length=1, description="Unique identifier")
    title: str = Field("", description="Optional document title (prepended to first chunk)")
    text: str = Field(..., min_length=1, description="Document body")


class IngestRequest(BaseModel):
    documents: list[IngestDocument] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    documents_added: int
    chunks_added: int
    total_chunks: int


# ── EVALUATE ───────────────────────────────────────────────────────────────
class EvaluateRequest(BaseModel):
    # Optional: limit evaluation to the first N queries (for faster turnaround).
    # Default None → use the full test set (~300 queries, takes minutes).
    max_queries: int | None = Field(None, ge=1, description="Limit to N queries for speed")
    rerank: bool = Field(True, description="Include the rerank stage")


class EvaluateResponse(BaseModel):
    num_queries: int
    metrics: dict[str, float]
    elapsed_seconds: float


# ── HEALTH ─────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    num_chunks: int
