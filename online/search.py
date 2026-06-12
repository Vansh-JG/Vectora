"""
The top-level search orchestrator. Ties retriever + fusion + reranker together.

USAGE:
    engine = SearchEngine()           # loads everything (slow, do this ONCE)
    results = engine.search(query)    # fast, runs the full pipeline

THE PIPELINE:
    query → dense (top 100) + sparse (top 100) → RRF fusion → cross-encoder rerank → top 10

This file owns no algorithms of its own — it just glues the pieces in
config-driven order. The advantage: changing the top-K or swapping models
is a one-line edit in config.py, not a code change.
"""
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import DENSE_TOP_K, SPARSE_TOP_K, RERANK_TOP_N
from online.retriever import Retriever
from online.fusion import reciprocal_rank_fusion
from online.reranker import Reranker, RerankedResult


def _dedupe_by_doc(results: list[RerankedResult]) -> list[RerankedResult]:
    """
    Keep only the highest-scoring chunk per doc_id, preserving sort order.

    Since `results` is already sorted DESCENDING by rerank_score, the first
    occurrence of each doc_id is the best one — we just keep it and drop
    later occurrences. O(N) pass with a set.
    """
    seen_docs = set()
    deduped = []
    for r in results:
        if r.doc_id not in seen_docs:
            seen_docs.add(r.doc_id)
            deduped.append(r)
    return deduped


class SearchEngine:
    def __init__(self):
        """Load all components. This is slow (~3-5s); do it once at startup."""
        self.retriever = Retriever()
        self.reranker = Reranker()
        print("SearchEngine ready.\n")

    def search(
        self,
        query: str,
        top_n: int = RERANK_TOP_N,
        dense_k: int = DENSE_TOP_K,
        sparse_k: int = SPARSE_TOP_K,
        rerank: bool = True,
        dedupe_by_doc: bool = True,
    ) -> list[RerankedResult]:
        """
        Run the full search pipeline for one query.

        Args:
            query:         raw query string
            top_n:         how many final results to return
            dense_k:       candidates to fetch from FAISS
            sparse_k:      candidates to fetch from BM25
            rerank:        if False, skip the cross-encoder step
            dedupe_by_doc: if True, return at most one chunk per doc_id —
                           keeps the highest-scoring chunk for each document

        Returns:
            List of RerankedResult, sorted by final relevance.

        WHY dedupe AFTER rerank?
          The cross-encoder might score chunk_0 lower than chunk_2 of the same
          doc. If we deduped BEFORE rerank we'd keep whichever the RRF stage
          put first, which may not be the best chunk to show. By reranking
          first and then deduping, we keep the genuinely-best chunk per doc.
        """
        # ── Stage 1: Dense + Sparse retrieval ──────────────────────────────
        dense_results = self.retriever.dense_search(query, k=dense_k)
        sparse_results = self.retriever.sparse_search(query, k=sparse_k)

        # ── Stage 2: Fuse via RRF ──────────────────────────────────────────
        fused = reciprocal_rank_fusion(dense_results, sparse_results)

        # ── Stage 3: Rerank (optional) ─────────────────────────────────────
        # Over-fetch (top_n * 4) when deduping so we have enough material to
        # fill top_n unique docs even if many chunks belong to the same doc.
        pool_size = top_n * 4 if dedupe_by_doc else top_n

        if rerank:
            reranked = self.reranker.rerank(query, fused, top_n=pool_size)
        else:
            # Wrap fused results as RerankedResults for return-type consistency.
            reranked = [
                RerankedResult(
                    chunk_id=f.chunk_id,
                    doc_id=f.doc_id,
                    text=f.text,
                    rerank_score=f.rrf_score,  # RRF score stands in for rerank score
                    final_rank=i + 1,
                    rrf_score=f.rrf_score,
                    dense_rank=f.dense_rank,
                    sparse_rank=f.sparse_rank,
                )
                for i, f in enumerate(fused[:pool_size])
            ]

        # ── Stage 4: Dedupe by doc_id (optional) ───────────────────────────
        if dedupe_by_doc:
            reranked = _dedupe_by_doc(reranked)

        # Re-assign final_rank after dedupe (positions shifted).
        for i, r in enumerate(reranked[:top_n], start=1):
            r.final_rank = i
        return reranked[:top_n]


if __name__ == "__main__":
    # End-to-end demo: build the engine, run a few queries, print results.
    engine = SearchEngine()

    queries = [
        "Does BRCA1 mutation increase risk of breast cancer?",
        "How does diffusion MRI work in newborn brain imaging?",
        "What is the effect of statins on cardiovascular events?",
    ]

    for query in queries:
        print("=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        t0 = time.time()
        results = engine.search(query, top_n=5)
        elapsed = (time.time() - t0) * 1000  # ms

        print(f"({elapsed:.0f}ms — {len(results)} results)\n")
        for r in results:
            print(f"  #{r.final_rank}  rerank={r.rerank_score:+.3f}  "
                  f"rrf={r.rrf_score:.4f}  dense_rank={r.dense_rank}  sparse_rank={r.sparse_rank}")
            print(f"        doc={r.doc_id}  {r.text[:130]}...\n")
