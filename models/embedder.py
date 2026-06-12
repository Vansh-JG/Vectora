"""
Wraps sentence-transformers to produce dense vector embeddings.

WHY sentence-transformers?
  Regular transformer models (BERT etc.) produce token-level outputs.
  sentence-transformers adds a pooling layer on top that collapses those
  token embeddings into ONE fixed-size vector per sentence/passage.
  That vector is what we store in FAISS and compare at query time.

HOW embedding works (conceptually):
  1. Tokenize text into subword tokens
  2. Run through transformer layers → contextual token embeddings
  3. Mean-pool all token embeddings → single fixed-dim vector
  4. L2-normalize → cosine similarity = dot product (FAISS-friendly)

The specific model (and its output dimension) is set in config.py.
Some models (e.g. BGE) want a query-side instruction prefix; we map those
in _QUERY_PREFIXES below.
"""
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EMBEDDING_MODEL, EMBEDDING_DIM


# BGE models were trained with an instruction prefix for queries only.
# This boosts retrieval quality — see the BGE paper, section 3.2.
# Documents do NOT get a prefix. MiniLM doesn't use prefixes at all.
_QUERY_PREFIXES = {
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5":  "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"Loading embedding model: {model_name}")
        # SentenceTransformer downloads the model on first run, then caches it.
        self.model = SentenceTransformer(model_name)
        self.dim = EMBEDDING_DIM
        # Look up the model's query prefix (empty string if none).
        self.query_prefix = _QUERY_PREFIXES.get(model_name, "")

    def embed(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Embed a list of texts into a float32 numpy array of shape (N, dim).

        Args:
            texts:         list of strings to embed
            batch_size:    how many texts to process at once (GPU/CPU memory tradeoff)
            show_progress: show tqdm progress bar

        Returns:
            np.ndarray of shape (len(texts), self.dim), dtype float32

        WHY batch_size=64?
          We process in batches rather than one-at-a-time because the transformer
          can parallelize across the batch dimension. 64 is a safe default for
          CPU. On GPU you'd push this to 256-512.

        WHY normalize_embeddings=True?
          Normalizing to unit length means cosine_similarity(a, b) = dot(a, b).
          FAISS's IndexFlatIP (inner product) then gives us cosine similarity
          for free, without a separate normalization step at query time.
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,   # L2-normalize each vector
            convert_to_numpy=True,       # return np.ndarray, not torch.Tensor
        )
        # Ensure float32 — FAISS requires it. encode() already returns float32
        # but being explicit protects against model changes.
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string. Returns shape (1, dim).

        Prepends the model-specific query prefix if one is defined (e.g.
        BGE models). For MiniLM, query_prefix is empty so this is a no-op.
        Documents are NOT prefixed — only queries.
        """
        prefixed = self.query_prefix + query
        return self.embed([prefixed], show_progress=False)


if __name__ == "__main__":
    embedder = Embedder()
    vecs = embedder.embed(["Hello world", "Neural information retrieval is fascinating"])
    print(f"Shape: {vecs.shape}")          # (2, 384)
    print(f"Dtype: {vecs.dtype}")          # float32
    # Dot product of two normalized vectors = cosine similarity.
    similarity = float(vecs[0] @ vecs[1])
    print(f"Cosine similarity: {similarity:.4f}")
