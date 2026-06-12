"""
Builds and persists a BM25 (sparse keyword) index for our chunks.

WHY BM25 alongside embeddings?
  Embeddings capture meaning but can miss exact terms — product names,
  rare proper nouns, code identifiers, numbers. BM25 catches those because
  it matches words directly. Hybrid (BM25 + embeddings) beats either alone.

WHAT BM25 SCORES (intuitively):
  For each (query, document) pair, BM25 produces a single number.
  Higher = better match. The score combines:
    1. How often query words appear in the document (term frequency)
    2. How RARE those words are across the whole corpus (inverse document
       frequency — common words like "the" get near-zero weight)
    3. Document length normalization (shorter docs aren't unfairly favored)

WHY rank_bm25 (the library)?
  Pure Python, zero infrastructure. Good for ≤100K docs. For massive
  corpora you'd use Elasticsearch or Tantivy, but those need servers.
  For learning + 5K docs, rank_bm25 is perfect.
"""
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import BM25_PATH


# A precompiled regex: matches sequences of letters/digits. This is faster
# than calling re.findall every call because the pattern compiles only once
# when this module is imported.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """
    Tokenize text for BM25: lowercase, strip punctuation, split on non-word chars.

    Example:
      "BRCA1 mutations cause cancer." → ["brca1", "mutations", "cause", "cancer"]

    WHY lowercase?
      So that "Cancer" and "cancer" are treated as the same word — otherwise
      BM25 would see them as completely different tokens and miss the match.

    WHY strip punctuation?
      "cancer." (with a period) and "cancer" would be different tokens.
      We don't want that.

    WHY no stopword removal here?
      Stopwords ("the", "a", "is"...) have very low IDF in BM25, so they
      contribute almost nothing to the score anyway. Removing them is a
      micro-optimization that complicates evaluation. Keep it simple.
    """
    # text.lower() makes everything lowercase.
    # _TOKEN_RE.findall() returns every match of the pattern as a list.
    return _TOKEN_RE.findall(text.lower())


def build_index(chunks: list[dict]) -> BM25Okapi:
    """
    Build a BM25Okapi index from a list of chunk dicts.

    Args:
        chunks: list of dicts with at least a "text" field
                (the same chunks we feed to the embedder)

    Returns:
        A BM25Okapi object you can query with .get_scores(query_tokens)

    HOW BM25Okapi builds the index:
      During __init__, it walks through every tokenized chunk and counts:
        - term frequency per chunk (how many times each word appears)
        - document frequency per term (how many chunks contain each word)
        - average chunk length (for length normalization)
      These statistics get used by the scoring formula at query time.
    """
    # Tokenize every chunk. This creates a list of lists — one token list per chunk.
    # We MUST keep the order identical to how we'll feed chunks to FAISS,
    # because the BM25 index uses positional integer IDs (chunks[0] is doc 0, etc.)
    # — matching what FAISS does — which lets us merge results by index later.
    print(f"Tokenizing {len(chunks)} chunks for BM25...")
    tokenized_chunks = [tokenize(c["text"]) for c in chunks]

    # BM25Okapi is the "Okapi BM25" variant — the original/standard formulation
    # from the 1994 paper. There are also BM25L and BM25Plus variants in the
    # same library, but BM25Okapi is the default everyone means by "BM25".
    print("Building BM25 index...")
    bm25 = BM25Okapi(tokenized_chunks)

    print(f"BM25 index built: {len(tokenized_chunks)} documents, "
          f"avg length {bm25.avgdl:.1f} tokens")
    return bm25


def save_index(bm25: BM25Okapi, path: Path = BM25_PATH) -> None:
    """
    Persist the BM25 index to disk using pickle.

    WHY pickle?
      Unlike FAISS, rank_bm25 doesn't have its own serialization. The BM25
      object is just a Python object with attributes (corpus stats, term
      frequencies, etc.). pickle serializes any Python object to bytes.

    SECURITY NOTE on pickle:
      Never load a pickle file from an untrusted source — pickle can execute
      arbitrary code on load. For our own offline-generated files, it's safe.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Open in "wb" mode = write binary. pickle writes raw bytes, not text.
    with open(path, "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 index saved: {path}")


def load_index(path: Path = BM25_PATH) -> BM25Okapi:
    """Load a previously saved BM25 index from disk."""
    if not path.exists():
        raise FileNotFoundError(f"No BM25 index at {path}. Run the offline pipeline first.")
    with open(path, "rb") as f:
        bm25 = pickle.load(f)
    print(f"BM25 index loaded ({len(bm25.doc_len)} documents)")
    return bm25


def search(bm25: BM25Okapi, query: str, top_k: int) -> tuple[list[float], list[int]]:
    """
    Search the BM25 index and return the top-K matching chunk indices.

    Args:
        bm25:  the BM25Okapi index
        query: raw query string (we tokenize it here)
        top_k: number of results to return

    Returns:
        (scores, chunk_indices) — both lists of length top_k.
        scores are raw BM25 scores (unbounded, can be 0 to ~10+).
        chunk_indices are 0-based positions matching how chunks were indexed.

    NOTE on scoring:
      BM25 scores are NOT comparable to cosine similarity scores from FAISS.
      One is unbounded keyword-overlap, the other is bounded [-1, 1] cosine.
      We'll handle this when combining results — using Reciprocal Rank Fusion
      (RRF) which only cares about RANKS, not raw scores. That sidesteps the
      problem entirely.
    """
    query_tokens = tokenize(query)

    # get_scores() returns a numpy array of shape (n_chunks,) — one score per chunk.
    # It does this by computing the BM25 formula for the query against every chunk.
    # For our 5K corpus, this is fast (~milliseconds).
    scores = bm25.get_scores(query_tokens)

    # We want the indices of the top_k highest scores.
    # np.argsort returns indices that would sort the array ASCENDING.
    # [::-1] reverses to descending. [:top_k] takes the first top_k.
    # We use argpartition for speed — it partially sorts only the top_k,
    # which is O(N) instead of O(N log N).
    import numpy as np
    if top_k >= len(scores):
        top_indices = np.argsort(scores)[::-1]
    else:
        # argpartition puts the top_k largest at the END of the array (unordered),
        # then we sort just those top_k to get them in proper order.
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    top_scores = scores[top_indices].tolist()
    return top_scores, top_indices.tolist()


if __name__ == "__main__":
    # Smoke test: build an index on 3 fake chunks and search it.
    fake_chunks = [
        {"chunk_id": "c0", "text": "BRCA1 mutations cause breast cancer in women."},
        {"chunk_id": "c1", "text": "Climate change affects ocean temperatures globally."},
        {"chunk_id": "c2", "text": "BRCA1 gene plays a role in DNA repair mechanisms."},
    ]
    bm25 = build_index(fake_chunks)

    query = "BRCA1 cancer"
    scores, indices = search(bm25, query, top_k=3)
    print(f"\nQuery: {query!r}")
    for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
        print(f"  #{rank}  score={score:.3f}  {fake_chunks[idx]['text']}")
