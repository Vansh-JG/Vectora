"""
Builds and persists a FAISS index for dense vector retrieval.

WHY FAISS?
  Naive nearest-neighbor search over N vectors = O(N * dim) dot products.
  For 5K docs that's fine. For 5M docs it's too slow.
  FAISS (Facebook AI Similarity Search) implements approximate nearest neighbor
  (ANN) algorithms that trade tiny accuracy losses for huge speed gains.

WHICH index type are we using?
  IndexFlatIP — "Flat" = exact (no approximation), "IP" = inner product.
  For 5K docs, exact search is fast enough AND gives perfect recall.
  When you scale to millions of docs, swap to IndexIVFPQ (inverted file +
  product quantization) — we'll cover that as an optimization later.

HOW FAISS works (conceptually):
  - You add vectors (numpy float32 arrays) to the index.
  - FAISS stores them in a flat array on CPU/GPU memory.
  - At query time, it computes dot products between the query vector and
    ALL stored vectors, then returns the top-K indices and their scores.
  - IndexFlatIP is exact — it tries every single vector.
"""
from pathlib import Path

import faiss
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EMBEDDING_DIM, FAISS_INDEX_PATH


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Build a FAISS IndexFlatIP from a numpy array of embeddings.

    Args:
        embeddings: shape (N, dim), dtype float32, L2-normalized

    Returns:
        A faiss.Index with N vectors added.
    """
    n, dim = embeddings.shape
    assert dim == EMBEDDING_DIM, f"Expected dim={EMBEDDING_DIM}, got {dim}"
    assert embeddings.dtype == np.float32, "FAISS requires float32"

    # IndexFlatIP: brute-force inner product search.
    # dim = 384 here (must match the embedding model's output dimension).
    index = faiss.IndexFlatIP(dim)

    # faiss.add() appends vectors. FAISS assigns sequential integer IDs
    # starting from 0 — these are the "FAISS IDs" we'll use to look up
    # chunk metadata later.
    index.add(embeddings)

    print(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def save_index(index: faiss.Index, path: Path = FAISS_INDEX_PATH) -> None:
    """Persist FAISS index to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # faiss.write_index serializes the index to a binary file.
    # This lets us load it instantly at query time without re-embedding.
    faiss.write_index(index, str(path))
    print(f"FAISS index saved: {path}")


def load_index(path: Path = FAISS_INDEX_PATH) -> faiss.Index:
    """Load a previously saved FAISS index from disk."""
    if not path.exists():
        raise FileNotFoundError(f"No FAISS index at {path}. Run the offline pipeline first.")
    index = faiss.read_index(str(path))
    print(f"FAISS index loaded: {index.ntotal} vectors")
    return index


def search(
    index: faiss.Index,
    query_vec: np.ndarray,
    top_k: int,
) -> tuple[list[float], list[int]]:
    """
    Search the index for the top-K nearest neighbors of query_vec.

    Args:
        index:     the FAISS index
        query_vec: shape (1, dim), L2-normalized float32
        top_k:     number of results to return

    Returns:
        (scores, faiss_ids) — both lists of length top_k.
        scores are inner products (= cosine similarities since vectors are normalized).
        faiss_ids are 0-based integer indices into the original embedding array.
    """
    # index.search() requires a 2D array: (num_queries, dim).
    # It returns two arrays: distances (scores) and indices (faiss_ids),
    # both of shape (num_queries, top_k).
    scores, faiss_ids = index.search(query_vec, top_k)

    # We only ever query one at a time, so squeeze out the batch dimension.
    return scores[0].tolist(), faiss_ids[0].tolist()


if __name__ == "__main__":
    # Smoke test: build a tiny index, search it.
    rng = np.random.default_rng(42)
    fake_embeddings = rng.random((100, EMBEDDING_DIM)).astype(np.float32)
    # Normalize so inner product = cosine similarity.
    norms = np.linalg.norm(fake_embeddings, axis=1, keepdims=True)
    fake_embeddings /= norms

    idx = build_index(fake_embeddings)
    query = fake_embeddings[0:1]  # search for the first vector (should be rank 1)
    scores, ids = search(idx, query, top_k=5)
    print(f"Top-5 IDs: {ids}")     # 0 should be first (self-match, score ≈ 1.0)
    print(f"Top-5 scores: {[f'{s:.4f}' for s in scores]}")
