"""
Cross-encoder reranker — the final precision boost.

THE PROBLEM WE'RE SOLVING:
  After fusion we have ~150 candidate chunks. The top 10 are "pretty good"
  but the order can be noisy — some genuinely-relevant chunks might be at
  rank 30; some keyword-matches might be at rank 3. We need to RE-ORDER
  the top candidates using a smarter model.

BI-ENCODER vs CROSS-ENCODER (key concept):
  - Bi-encoder (our embedder): encodes query and doc INDEPENDENTLY into
    vectors, compares with dot product. Fast because doc vectors can be
    precomputed offline. Less accurate because the model never sees query
    and doc together.
  - Cross-encoder (this file): feeds query AND doc into the same forward
    pass. The model's attention layers compare every query token against
    every doc token. ~100x more accurate per pair, but ~100x slower —
    we can't precompute, and we must run the model live per query/doc pair.

WHY THIS WORKS WELL IN A PIPELINE:
  Retrieve N=100 fast with bi-encoders + BM25 → rerank just those 100
  with a cross-encoder → return top 10. Total cost: 1 query embedding +
  100 cross-encoder calls (~200ms on CPU). Same accuracy as cross-encoding
  the whole corpus, at a tiny fraction of the cost.

MODEL: cross-encoder/ms-marco-MiniLM-L-6-v2
  Trained on MS MARCO (a passage-ranking dataset of ~1M Bing queries with
  human relevance judgments). Specifically tuned for "query + passage →
  relevance score". Outputs a single logit (unbounded float, higher = more
  relevant). Good enough quality for our needs; ~22M params, runs on CPU.
"""
from dataclasses import dataclass
from pathlib import Path

from sentence_transformers import CrossEncoder

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import RERANKER_MODEL
from online.fusion import FusedResult


@dataclass
class RerankedResult:
    """A result after cross-encoder reranking."""
    chunk_id: str
    doc_id: str
    text: str
    rerank_score: float     # cross-encoder score (unbounded; higher = more relevant)
    final_rank: int         # 1-based rank after reranking
    # Carry forward retrieval context for debugging/analysis:
    rrf_score: float
    dense_rank: int | None
    sparse_rank: int | None


class Reranker:
    def __init__(self, model_name: str = RERANKER_MODEL):
        """
        Load the cross-encoder model once.

        Like the embedder, this is slow at startup (~2s) but the loaded model
        is held in memory and reused for every query.
        """
        print(f"Loading cross-encoder reranker: {model_name}")
        # CrossEncoder is sentence-transformers' wrapper around HuggingFace
        # cross-encoder checkpoints. The .predict() method handles batching
        # and returns scores as a numpy array.
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[FusedResult],
        top_n: int,
    ) -> list[RerankedResult]:
        """
        Score each (query, candidate) pair with the cross-encoder, return top_n.

        Args:
            query:      raw query string
            candidates: fused results from RRF (typically ~100-200)
            top_n:      how many to return after reranking (typically 10)

        Returns:
            List of RerankedResult of length min(top_n, len(candidates)),
            sorted by rerank_score DESCENDING.

        Why predict on pairs:
          Cross-encoders take pairs as input — a list of [query, passage]
          two-element lists. The model processes each pair through its
          transformer layers and outputs a single relevance score.
        """
        if not candidates:
            return []

        # Build the list of (query, passage) pairs the model expects.
        # Same query repeated, different passages — the model handles batching.
        pairs = [[query, c.text] for c in candidates]

        # predict() returns a numpy array of shape (len(pairs),).
        # show_progress_bar=False because we're often serving live queries
        # and don't want noisy logs per request.
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Attach scores to candidates and sort.
        # We pair each candidate with its score, sort by score descending,
        # then build RerankedResult objects with final_rank assigned by position.
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda pair: pair[1], reverse=True)

        results = []
        for rank, (cand, score) in enumerate(scored[:top_n], start=1):
            results.append(RerankedResult(
                chunk_id=cand.chunk_id,
                doc_id=cand.doc_id,
                text=cand.text,
                rerank_score=float(score),
                final_rank=rank,
                rrf_score=cand.rrf_score,
                dense_rank=cand.dense_rank,
                sparse_rank=cand.sparse_rank,
            ))
        return results


if __name__ == "__main__":
    # Quick smoke test on a tiny hand-built batch.
    from online.fusion import FusedResult

    candidates = [
        FusedResult("c1", "doc1",
                    "BRCA1 is a tumor suppressor gene involved in DNA repair.",
                    rrf_score=0.05, dense_rank=1, sparse_rank=1),
        FusedResult("c2", "doc2",
                    "Climate change is altering ocean ecosystems worldwide.",
                    rrf_score=0.04, dense_rank=2, sparse_rank=None),
        FusedResult("c3", "doc3",
                    "Mutations in BRCA1 significantly increase breast cancer risk.",
                    rrf_score=0.03, dense_rank=None, sparse_rank=2),
    ]

    reranker = Reranker()
    results = reranker.rerank("What does BRCA1 do?", candidates, top_n=3)
    for r in results:
        print(f"#{r.final_rank}  score={r.rerank_score:+.4f}  {r.text[:80]}")
    # Expected: c1 and c3 (both about BRCA1) score highest; c2 (climate) at bottom.
