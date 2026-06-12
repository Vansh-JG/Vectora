"""
The offline pipeline — run this ONCE to prepare everything for search.

Steps performed:
  1. Load the SciFact corpus from disk (data/raw/corpus.jsonl).
     (If it's not there yet, run offline/data_loader.py first.)
  2. Chunk every document into ~256-token overlapping windows.
  3. Embed every chunk with sentence-transformers → numpy array of vectors.
  4. Build a FAISS index from the vectors and save it.
  5. Build a BM25 index from the same chunks and save it.
  6. Save the chunk metadata (chunk_id → doc_id, text) as JSONL — this is
     what lets us turn FAISS/BM25 integer indices back into real text.

After this runs, data/processed/ contains:
  faiss.index    — vector index for dense retrieval
  bm25.pkl       — keyword index for sparse retrieval
  metadata.jsonl — one record per chunk, in the SAME ORDER as the indices

The "same order" invariant is critical: position 0 in the FAISS index
corresponds to line 0 in metadata.jsonl corresponds to chunk 0 in BM25.
This is how we tie the three together at query time.
"""
import json
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    FAISS_INDEX_PATH,
    BM25_PATH,
    METADATA_PATH,
)
from offline import data_loader, chunker, faiss_index, bm25_index
from models.embedder import Embedder


def save_metadata(chunks: list[dict], path: Path = METADATA_PATH) -> None:
    """
    Save chunk metadata as JSONL. Position in this file = FAISS/BM25 index ID.

    Each line:
      {"chunk_id": "doc_001_chunk_0", "doc_id": "doc_001",
       "text": "...", "chunk_idx": 0}
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")
    print(f"Metadata saved: {path} ({len(chunks)} records)")


def run() -> None:
    """Execute the full offline pipeline end-to-end."""
    start = time.time()

    # ── Step 1: Load corpus ────────────────────────────────────────────────
    corpus_path = DATA_RAW_DIR / "corpus.jsonl"
    if not corpus_path.exists():
        print(f"Corpus not found at {corpus_path}. Downloading...")
        data_loader.load_and_save_corpus()
        data_loader.load_and_save_queries()
        data_loader.load_and_save_qrels()

    print(f"\n[1/5] Loading corpus from {corpus_path}")
    documents = data_loader.read_jsonl(corpus_path)
    print(f"      Loaded {len(documents)} documents")

    # ── Step 2: Chunk ──────────────────────────────────────────────────────
    print(f"\n[2/5] Chunking documents")
    chunks = chunker.chunk_corpus(documents)

    # ── Step 3: Embed ──────────────────────────────────────────────────────
    print(f"\n[3/5] Generating embeddings")
    embedder = Embedder()
    # Pull out just the texts for embedding — embedder doesn't care about IDs.
    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed(texts)
    # Sanity check: embedding count must match chunk count, or our ID
    # mapping will be off by one and produce silent bugs at query time.
    assert len(embeddings) == len(chunks), "Embedding/chunk count mismatch!"

    # ── Step 4: Build & save FAISS index ───────────────────────────────────
    print(f"\n[4/5] Building FAISS index")
    faiss_idx = faiss_index.build_index(embeddings)
    faiss_index.save_index(faiss_idx, FAISS_INDEX_PATH)

    # ── Step 5: Build & save BM25 index + metadata ─────────────────────────
    print(f"\n[5/5] Building BM25 index")
    bm25_idx = bm25_index.build_index(chunks)
    bm25_index.save_index(bm25_idx, BM25_PATH)

    save_metadata(chunks, METADATA_PATH)

    # ── Done ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    print(f"\nOffline pipeline complete in {elapsed:.1f}s")
    print(f"  Documents:  {len(documents)}")
    print(f"  Chunks:     {len(chunks)}")
    print(f"  Embeddings: {embeddings.shape}")
    print(f"  Saved to:   {DATA_PROCESSED_DIR}")


if __name__ == "__main__":
    run()
