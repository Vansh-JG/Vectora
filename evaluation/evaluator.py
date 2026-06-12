"""
End-to-end evaluation runner.

Loads SciFact test queries + qrels, runs each query through 4 retrieval
configurations, computes Recall@K and MRR, prints a comparison table.

The 4 configurations:
  1. DENSE   — FAISS only, top-K by cosine similarity
  2. SPARSE  — BM25 only, top-K by keyword score
  3. HYBRID  — Dense + Sparse fused with RRF (no rerank)
  4. RERANK  — Hybrid + cross-encoder rerank (the full pipeline)

WHY THIS MATTERS:
  Each configuration adds complexity (and latency). The numbers will tell
  us whether each layer EARNS its keep. If hybrid only beats dense by 1%
  but doubles latency, that's a bad tradeoff. If it beats by 10%, worth it.
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import DATA_RAW_DIR, DENSE_TOP_K, SPARSE_TOP_K
from online.retriever import Retriever
from online.reranker import Reranker
from online.fusion import reciprocal_rank_fusion
from evaluation.metrics import evaluate, chunks_to_doc_ranking


def load_queries(path: Path) -> dict[str, str]:
    """Load queries.jsonl into a {query_id: text} dict."""
    queries = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            queries[row["query_id"]] = row["text"]
    return queries


def load_qrels(path: Path, min_score: int = 1) -> dict[str, set[str]]:
    """
    Load qrels into {query_id: {relevant_doc_id, ...}}.

    SciFact scores are 0 (not relevant), 1 (relevant), or 2 (highly relevant).
    We treat anything >= min_score as relevant — for binary relevance metrics.
    """
    qrels: dict[str, set[str]] = defaultdict(set)
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["score"] >= min_score:
                qrels[row["query_id"]].add(row["doc_id"])
    return dict(qrels)


def run_evaluation():
    # ── Load test set ──────────────────────────────────────────────────────
    all_queries = load_queries(DATA_RAW_DIR / "queries.jsonl")
    qrels = load_qrels(DATA_RAW_DIR / "qrels_test.jsonl")
    print(f"Loaded {len(qrels)} test queries with ground-truth labels")

    # Restrict to queries that actually have qrels (a small subset of 1109).
    test_queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    print(f"Will evaluate on {len(test_queries)} queries\n")

    # ── Load retriever + reranker once ─────────────────────────────────────
    retriever = Retriever()
    reranker = Reranker()
    print()

    # We'll record per-query doc rankings for each configuration, then
    # compute metrics over all of them at the end.
    results_per_config: dict[str, dict[str, list[str]]] = {
        "dense": {},
        "sparse": {},
        "hybrid": {},
        "rerank": {},
    }
    timings: dict[str, list[float]] = defaultdict(list)

    # ── Run all 4 configs on each query ────────────────────────────────────
    for i, (qid, query) in enumerate(test_queries.items(), start=1):
        if i % 25 == 0 or i == len(test_queries):
            print(f"  [{i}/{len(test_queries)}] processed")

        # We can compute dense and sparse once per query, then reuse them
        # for the hybrid and rerank configurations. Saves a lot of compute.
        t0 = time.time()
        dense_results = retriever.dense_search(query, k=DENSE_TOP_K)
        timings["dense"].append(time.time() - t0)

        t0 = time.time()
        sparse_results = retriever.sparse_search(query, k=SPARSE_TOP_K)
        timings["sparse"].append(time.time() - t0)

        # Convert each retrieval to a doc-level ranking for metrics.
        results_per_config["dense"][qid] = chunks_to_doc_ranking(
            [r.doc_id for r in dense_results]
        )
        results_per_config["sparse"][qid] = chunks_to_doc_ranking(
            [r.doc_id for r in sparse_results]
        )

        # Hybrid: RRF over dense + sparse (cheap).
        t0 = time.time()
        fused = reciprocal_rank_fusion(dense_results, sparse_results)
        timings["hybrid"].append(time.time() - t0)
        results_per_config["hybrid"][qid] = chunks_to_doc_ranking(
            [f.doc_id for f in fused]
        )

        # Rerank: cross-encoder over the fused list (expensive).
        # We rerank a wider pool here (200 candidates) because we want to
        # measure the reranker's full potential, not artificially limit it.
        t0 = time.time()
        reranked = reranker.rerank(query, fused[:200], top_n=200)
        timings["rerank"].append(time.time() - t0)
        results_per_config["rerank"][qid] = chunks_to_doc_ranking(
            [r.doc_id for r in reranked]
        )

    # ── Compute and print metrics ──────────────────────────────────────────
    print("\n" + "=" * 84)
    print(f"{'Config':<12} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'R@100':>8} {'MRR':>8} {'avg ms':>10}")
    print("=" * 84)

    for config in ["dense", "sparse", "hybrid", "rerank"]:
        m = evaluate(results_per_config[config], qrels, k_values=(1, 5, 10, 100))
        avg_ms = (sum(timings[config]) / len(timings[config])) * 1000
        print(f"{config:<12} "
              f"{m['recall@1']:>8.4f} "
              f"{m['recall@5']:>8.4f} "
              f"{m['recall@10']:>8.4f} "
              f"{m['recall@100']:>8.4f} "
              f"{m['mrr']:>8.4f} "
              f"{avg_ms:>10.1f}")
    print("=" * 84)
    print("R@K = Recall@K (fraction of relevant docs found in top K)")
    print("MRR = Mean Reciprocal Rank (1/rank of first relevant doc, averaged)")
    print("avg ms = average latency per query for THIS stage only "
          "(rerank stage adds to hybrid, not replaces)")


if __name__ == "__main__":
    run_evaluation()
