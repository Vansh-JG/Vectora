"""
Information Retrieval metrics: Recall@K and Mean Reciprocal Rank (MRR).

THE PROBLEM THESE SOLVE:
  We need objective numbers to compare retrieval configurations
  (dense vs sparse vs hybrid vs hybrid+rerank). "It looks good" doesn't
  scale. Metrics turn quality into a number we can chart and optimize.

RECALL@K — "did we find the right stuff at all?"
  Recall@K = (# of relevant docs found in top K) / (total # of relevant docs)
  Range: [0.0, 1.0]. 1.0 = perfect coverage in top K.

MRR — "did we put the right stuff at the top?"
  RR for one query = 1 / (rank of first relevant doc), or 0 if not found.
  MRR = average RR across all queries.
  Range: [0.0, 1.0]. 1.0 = first relevant doc is always at position 1.

WHY BOTH?
  Recall measures coverage; MRR measures ordering. A system that crams 10
  relevant docs into positions 1-10 has the same Recall@10 as one that
  puts them at 91-100, but very different MRR. Both matter.
"""
from collections import defaultdict


def chunks_to_doc_ranking(chunk_doc_ids: list[str]) -> list[str]:
    """
    Collapse a chunk-ranked list into a doc-ranked list (preserving order).

    Example:
        chunks: [c1@docA, c2@docA, c3@docB, c4@docA, c5@docC]
        docs:   [docA, docB, docC]                  ← deduped, in order

    WHY?
      Our system ranks chunks, but ground truth is at document level.
      Multiple chunks from the same doc shouldn't double-count. We keep
      only the FIRST occurrence of each doc — that's the rank that
      matters for evaluation.
    """
    seen = set()
    docs = []
    for doc_id in chunk_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            docs.append(doc_id)
    return docs


def recall_at_k(retrieved_docs: list[str], relevant_docs: set[str], k: int) -> float:
    """
    Recall@K for a single query.

    Args:
        retrieved_docs: doc IDs ranked by our system, best first
        relevant_docs:  set of doc IDs that are TRULY relevant (from qrels)
        k:              cutoff — only consider the top K retrieved docs

    Returns:
        float in [0.0, 1.0]
    """
    if not relevant_docs:
        # Can't compute recall without ground truth — skip this query.
        # Returning 0 would unfairly penalize the system.
        return float("nan")

    # Take the first K docs and intersect with the relevant set.
    # `set(...)` makes the intersection O(K) instead of O(K * |relevant|).
    top_k = set(retrieved_docs[:k])
    hits = top_k & relevant_docs

    return len(hits) / len(relevant_docs)


def reciprocal_rank(retrieved_docs: list[str], relevant_docs: set[str]) -> float:
    """
    Reciprocal Rank for a single query.

    Returns 1/rank of the FIRST relevant doc in retrieved_docs.
    Returns 0.0 if no relevant doc is in retrieved_docs.

    Args:
        retrieved_docs: doc IDs ranked by our system, best first
        relevant_docs:  set of doc IDs that are TRULY relevant (from qrels)
    """
    if not relevant_docs:
        return float("nan")

    # enumerate gives us position (0-based); we want 1-based ranks.
    for i, doc_id in enumerate(retrieved_docs):
        if doc_id in relevant_docs:
            return 1.0 / (i + 1)
    return 0.0   # no relevant doc found in retrieved list


def evaluate(
    per_query_results: dict[str, list[str]],
    qrels: dict[str, set[str]],
    k_values: list[int] = (1, 5, 10, 100),
) -> dict[str, float]:
    """
    Run all metrics over a batch of queries and return averages.

    Args:
        per_query_results: {query_id: [retrieved_doc_id, ...]} sorted best first
        qrels:             {query_id: {relevant_doc_id, ...}} ground truth
        k_values:          recall cutoffs to compute (e.g. 1, 5, 10, 100)

    Returns:
        Dict like {"recall@1": 0.42, "recall@5": 0.78, "mrr": 0.55, ...}

    HOW IT WORKS:
      For each query that has ground-truth labels:
        - Compute Recall@K for each K
        - Compute Reciprocal Rank (for MRR)
      Average each metric across all evaluable queries.
    """
    # `defaultdict(list)` returns an empty list for any new key — saves us
    # writing `if key not in dict: dict[key] = []`.
    metric_values = defaultdict(list)

    for query_id, relevant_set in qrels.items():
        if not relevant_set:
            continue
        # If our system has no results for this query, we still evaluate
        # — it'll just score 0 on everything, which is correct.
        retrieved = per_query_results.get(query_id, [])

        for k in k_values:
            metric_values[f"recall@{k}"].append(recall_at_k(retrieved, relevant_set, k))

        metric_values["mrr"].append(reciprocal_rank(retrieved, relevant_set))

    # Average each metric. `sum(...) / len(...)` is the simple way; we
    # skip NaN values (queries with no ground truth) defensively.
    averaged = {}
    for metric, values in metric_values.items():
        valid = [v for v in values if v == v]  # NaN != NaN, so v == v filters them out
        averaged[metric] = sum(valid) / len(valid) if valid else 0.0

    averaged["num_queries"] = len([1 for q in qrels.values() if q])
    return averaged


if __name__ == "__main__":
    # Smoke test: hand-built tiny example with known expected outputs.
    qrels = {
        "q1": {"docA", "docB"},
        "q2": {"docX"},
        "q3": {"docZ"},
    }
    results = {
        "q1": ["docA", "docC", "docB", "docD"],   # both relevant found; first at #1
        "q2": ["docY", "docX"],                    # one relevant; first at #2
        "q3": ["docM", "docN", "docO"],            # missed entirely
    }
    out = evaluate(results, qrels, k_values=(1, 3, 5))
    print("Sanity check on hand-built example:")
    for metric, value in out.items():
        print(f"  {metric:<15} {value:.4f}")
    # Expected (verified):
    #   recall@1   = (1/2 + 0/1 + 0/1) / 3 = 0.1667
    #   recall@3   = (2/2 + 1/1 + 0/1) / 3 = 0.6667   (docX is at position 2 of q2)
    #   recall@5   = (2/2 + 1/1 + 0/1) / 3 = 0.6667
    #   mrr        = (1/1 + 1/2 + 0)   / 3 = 0.5
