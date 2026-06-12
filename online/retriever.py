"""
The Retriever — the online pipeline's first stage.

Loads the FAISS index, BM25 index, and chunk metadata into memory once,
then exposes two retrieval methods:

  retriever.dense_search(query, k)   → top-k chunks by embedding similarity
  retriever.sparse_search(query, k)  → top-k chunks by BM25 score

Each method returns a list of `RetrievalResult` objects — small dataclasses
holding the chunk_id, the chunk text, the score, and the rank.

WHY ENCAPSULATE THIS IN A CLASS?
  In production, a single server process handles thousands of queries.
  Loading the FAISS index from disk takes ~100ms; loading BM25 takes longer.
  We load them ONCE at startup, hold them in instance variables, and reuse
  them for every query. A class is just the cleanest way to bundle that
  loaded state with the methods that use it.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    FAISS_INDEX_PATH,
    BM25_PATH,
    METADATA_PATH,
    DENSE_TOP_K,
    SPARSE_TOP_K,
)
from offline import faiss_index, bm25_index
from models.embedder import Embedder


# A `dataclass` is a Python decorator that auto-generates __init__, __repr__,
# and __eq__ for a class based on its type-annotated fields. Cleaner than
# writing those manually for simple data containers.
@dataclass
class RetrievalResult:
    """A single result from dense or sparse retrieval."""
    chunk_id: str    # e.g. "4983_chunk_0"
    doc_id: str      # the parent document ID, e.g. "4983"
    text: str        # the chunk's text content
    score: float     # raw score from the retriever (cosine for dense, BM25 for sparse)
    rank: int        # 1-based rank within this retriever's results
    source: str      # "dense" or "sparse" — useful for debugging/fusion


class Retriever:
    def __init__(
        self,
        faiss_path: Path = FAISS_INDEX_PATH,
        bm25_path: Path = BM25_PATH,
        metadata_path: Path = METADATA_PATH,
    ):
        """
        Load all offline artifacts into memory.

        This is the SLOW part — happens once per process startup.
        After this, queries are fast because everything is in RAM.
        """
        print("Loading retriever components...")

        # The FAISS vector index (the dense retrieval engine).
        self.faiss = faiss_index.load_index(faiss_path)

        # The BM25 keyword index (the sparse retrieval engine).
        self.bm25 = bm25_index.load_index(bm25_path)

        # The embedding model — used to embed incoming queries at search time.
        self.embedder = Embedder()

        # The chunk metadata: position i in this list corresponds to FAISS ID i
        # AND BM25 internal index i. This is THE bridge from index IDs back
        # to readable chunk content. Loaded into a list (not a generator)
        # because we need O(1) random access by index.
        self.metadata: list[dict] = self._load_metadata(metadata_path)

        # Sanity check: FAISS, BM25, and metadata must all have the same length.
        # If they don't, the offline pipeline was inconsistent and we'd return
        # garbage results.
        assert self.faiss.ntotal == len(self.metadata), (
            f"FAISS size ({self.faiss.ntotal}) != metadata size ({len(self.metadata)})"
        )
        # bm25.doc_len is an array storing each document's length — its size = doc count.
        assert len(self.bm25.doc_len) == len(self.metadata), (
            f"BM25 size ({len(self.bm25.doc_len)}) != metadata size ({len(self.metadata)})"
        )

        print(f"Retriever ready: {len(self.metadata)} chunks loaded")

    @staticmethod
    def _load_metadata(path: Path) -> list[dict]:
        """Read metadata.jsonl into a list of dicts, one per chunk."""
        # `@staticmethod` means this function doesn't use `self` — it doesn't
        # need an instance to run. We mark it static for clarity and because
        # it's a pure helper, but it lives inside the class for namespace tidiness.
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    # ── DENSE SEARCH ───────────────────────────────────────────────────────
    def dense_search(self, query: str, k: int = DENSE_TOP_K) -> list[RetrievalResult]:
        """
        Embed the query and find the top-k chunks by cosine similarity in FAISS.

        Args:
            query: raw query string
            k:     how many candidates to return

        Returns:
            List of RetrievalResult, sorted by similarity DESCENDING (best first).

        TIMING (on our 7,295-chunk corpus):
          - embed_query: ~20ms (one forward pass through the embedding model)
          - faiss search: ~1ms (brute force is plenty fast at this scale)
        """
        # Step 1: Embed the query. Returns shape (1, 384) — a batch of 1.
        query_vec = self.embedder.embed_query(query)

        # Step 2: Search the FAISS index for the top-k nearest vectors.
        # scores → cosine similarities in [-1, 1] (higher = more similar)
        # faiss_ids → integer positions into our metadata list
        scores, faiss_ids = faiss_index.search(self.faiss, query_vec, k)

        # Step 3: Map FAISS IDs back to chunk metadata.
        # Position in scores/faiss_ids = rank (best first).
        results = []
        for rank, (faiss_id, score) in enumerate(zip(faiss_ids, scores), start=1):
            # FAISS returns -1 for "no result" when k > total docs in index.
            # Defensive check — shouldn't happen at our scale but cheap insurance.
            if faiss_id < 0:
                continue
            chunk = self.metadata[faiss_id]
            results.append(RetrievalResult(
                chunk_id=chunk["chunk_id"],
                doc_id=chunk["doc_id"],
                text=chunk["text"],
                score=float(score),
                rank=rank,
                source="dense",
            ))
        return results

    # ── SPARSE SEARCH ──────────────────────────────────────────────────────
    def sparse_search(self, query: str, k: int = SPARSE_TOP_K) -> list[RetrievalResult]:
        """
        Tokenize the query and find the top-k chunks by BM25 score.

        Args:
            query: raw query string
            k:     how many candidates to return

        Returns:
            List of RetrievalResult, sorted by BM25 score DESCENDING.

        BM25 scores are unbounded floats. They're NOT comparable to dense
        scores, but that's OK — RRF (in fusion.py) only uses RANKS, not scores.
        """
        # The bm25_index.search helper does tokenize + score + sort internally.
        scores, chunk_indices = bm25_index.search(self.bm25, query, k)

        results = []
        for rank, (idx, score) in enumerate(zip(chunk_indices, scores), start=1):
            chunk = self.metadata[idx]
            results.append(RetrievalResult(
                chunk_id=chunk["chunk_id"],
                doc_id=chunk["doc_id"],
                text=chunk["text"],
                score=float(score),
                rank=rank,
                source="sparse",
            ))
        return results


if __name__ == "__main__":
    # Smoke test: load the retriever and run a query both ways.
    retriever = Retriever()

    query = "What role does BRCA1 play in cancer?"
    print(f"\nQuery: {query!r}\n")

    print("─── Dense (FAISS) top 5 ───")
    for r in retriever.dense_search(query, k=5):
        print(f"  #{r.rank}  score={r.score:.4f}  doc={r.doc_id}")
        print(f"       {r.text[:120]}...")

    print("\n─── Sparse (BM25) top 5 ───")
    for r in retriever.sparse_search(query, k=5):
        print(f"  #{r.rank}  score={r.score:.4f}  doc={r.doc_id}")
        print(f"       {r.text[:120]}...")
