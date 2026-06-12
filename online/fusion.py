"""
Reciprocal Rank Fusion (RRF) — combines multiple ranked lists into one.

WHY RRF?
  Dense scores (cosine similarity) and sparse scores (BM25) live in totally
  different ranges — you can't just average them. RRF ignores raw scores
  and uses only RANKS, which makes it robust to score-distribution mismatches.

THE FORMULA:
  RRF(d) = Σ  1 / (k + rank_i(d))
         i

  For each document d, sum over each ranked list i:
    - rank_i(d) is d's position in list i (1-based, lower = better)
    - k is a smoothing constant (typically 60)
    - if d doesn't appear in list i, it contributes 0 (we just skip it)

EXAMPLE:
  Dense ranks doc A at #1, doc B at #2.
  Sparse ranks doc A at #5, doc B at #1, doc C at #2.

  RRF(A) = 1/(60+1) + 1/(60+5) = 0.0164 + 0.0154 = 0.0318
  RRF(B) = 1/(60+2) + 1/(60+1) = 0.0161 + 0.0164 = 0.0325  ← winner
  RRF(C) = 0       + 1/(60+2) = 0.0161

  Doc B wins because it ranks high in BOTH lists — the RRF intuition.

WHY k=60?
  The original RRF paper (Cormack et al., 2009) found 60 worked well across
  many TREC datasets. Higher k = smoother, less sensitive to outliers in
  top ranks. Lower k = top ranks dominate more. 60 is the well-known default.
"""
from dataclasses import dataclass
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import RRF_K
from online.retriever import RetrievalResult


@dataclass
class FusedResult:
    """A single fused result after combining dense + sparse rankings."""
    chunk_id: str
    doc_id: str
    text: str
    rrf_score: float        # the combined RRF score (higher = better)
    dense_rank: int | None  # rank in the dense list, or None if not present
    sparse_rank: int | None # rank in the sparse list, or None if not present


def reciprocal_rank_fusion(
    dense_results: list[RetrievalResult],
    sparse_results: list[RetrievalResult],
    k: int = RRF_K,
) -> list[FusedResult]:
    """
    Fuse dense and sparse ranked lists into one ranked list via RRF.

    Args:
        dense_results:  list of RetrievalResult from dense retrieval (sorted, best first)
        sparse_results: list of RetrievalResult from sparse retrieval (sorted, best first)
        k:              RRF smoothing constant (default 60)

    Returns:
        List of FusedResult sorted by rrf_score DESCENDING.
        Length = number of UNIQUE chunks across both lists.

    DEDUPLICATION:
      A chunk can appear in both dense and sparse lists. We treat them as
      the same item (by chunk_id) and SUM their RRF contributions. That's
      why chunks appearing in both lists score higher.
    """
    # A dict keyed by chunk_id, accumulating RRF scores and metadata as we go.
    # We use a dict (not a list) for O(1) lookups when the same chunk appears
    # in both lists.
    fused: dict[str, dict] = {}

    # Helper: add one result's RRF contribution to the running total.
    def add_contribution(result: RetrievalResult, source: str) -> None:
        # The RRF contribution from this list for this rank.
        contribution = 1.0 / (k + result.rank)

        if result.chunk_id not in fused:
            # First time seeing this chunk — initialize its entry.
            fused[result.chunk_id] = {
                "chunk_id": result.chunk_id,
                "doc_id": result.doc_id,
                "text": result.text,
                "rrf_score": 0.0,
                "dense_rank": None,
                "sparse_rank": None,
            }
        # Always accumulate the score.
        fused[result.chunk_id]["rrf_score"] += contribution
        # Record this rank under the right source ("dense" or "sparse").
        fused[result.chunk_id][f"{source}_rank"] = result.rank

    for result in dense_results:
        add_contribution(result, "dense")
    for result in sparse_results:
        add_contribution(result, "sparse")

    # Convert dict values to FusedResult objects.
    fused_results = [
        FusedResult(
            chunk_id=item["chunk_id"],
            doc_id=item["doc_id"],
            text=item["text"],
            rrf_score=item["rrf_score"],
            dense_rank=item["dense_rank"],
            sparse_rank=item["sparse_rank"],
        )
        for item in fused.values()
    ]

    # Sort by RRF score, DESCENDING (best first).
    # `key=lambda x: x.rrf_score` says "sort by this attribute".
    # `reverse=True` flips ascending sort to descending.
    fused_results.sort(key=lambda x: x.rrf_score, reverse=True)
    return fused_results


if __name__ == "__main__":
    # Smoke test: feed the function a tiny hand-built example to verify
    # the math matches the example in the docstring.
    from online.retriever import RetrievalResult

    dense = [
        RetrievalResult("A", "doc1", "text A", 0.9, 1, "dense"),
        RetrievalResult("B", "doc2", "text B", 0.8, 2, "dense"),
    ]
    sparse = [
        RetrievalResult("B", "doc2", "text B", 18.0, 1, "sparse"),
        RetrievalResult("C", "doc3", "text C", 16.0, 2, "sparse"),
        RetrievalResult("A", "doc1", "text A", 14.0, 5, "sparse"),
    ]

    fused = reciprocal_rank_fusion(dense, sparse, k=60)
    print(f"{'chunk':<5} {'rrf_score':<12} {'dense_rank':<12} {'sparse_rank':<12}")
    for r in fused:
        print(f"{r.chunk_id:<5} {r.rrf_score:<12.4f} {str(r.dense_rank):<12} {str(r.sparse_rank):<12}")
    # Expected order: B (in both, both high) → A (in both) → C (sparse only)
