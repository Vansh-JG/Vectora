"""
Incremental ingestion — add new documents to the running search engine.

THE TRICKY PART:
  FAISS supports appending vectors with index.add() — cheap, ~O(N) for N new vectors.
  rank_bm25 does NOT support incremental adds. Its scores depend on corpus-wide
  statistics (avg doc length, term frequencies), so adding a doc invalidates
  the cached state. We rebuild BM25 from scratch on each ingest.

  At small scale this is fine (rebuilding 7K chunks takes ~3 seconds).
  At production scale you'd use Elasticsearch or build a custom incremental
  BM25 implementation. We'll discuss this tradeoff in comments below.

WHAT THIS MODULE DOES:
  - Chunk new documents
  - Embed their chunks (one model call)
  - Append to in-memory FAISS index
  - Rebuild in-memory BM25 index from ALL chunks (old + new)
  - Append to in-memory metadata list
  - Persist all three artifacts to disk so the new state survives server restart
"""
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import FAISS_INDEX_PATH, BM25_PATH, METADATA_PATH
from offline import chunker, bm25_index, faiss_index
from online.retriever import Retriever


def ingest_documents(
    retriever: Retriever,
    documents: list[dict],   # each: {doc_id, title, text}
) -> dict:
    """
    Add new documents to the live Retriever (in-memory) and persist to disk.

    Args:
        retriever: the live Retriever — we mutate its FAISS/BM25/metadata
        documents: list of {doc_id, title, text} dicts

    Returns:
        Summary dict: {documents_added, chunks_added, total_chunks}
    """
    # ── Step 1: chunk the new documents ────────────────────────────────────
    new_chunks = chunker.chunk_corpus(documents)
    if not new_chunks:
        return {"documents_added": 0, "chunks_added": 0, "total_chunks": len(retriever.metadata)}

    # ── Step 2: embed the new chunks ───────────────────────────────────────
    # Reuse the retriever's embedder so we don't load the model again.
    texts = [c["text"] for c in new_chunks]
    new_embeddings = retriever.embedder.embed(texts)

    # ── Step 3: append to FAISS ────────────────────────────────────────────
    # FAISS lets us add() more vectors at any time. The new ones get the
    # NEXT sequential IDs (e.g. if we had 7295 vectors, new ones are 7295, 7296...)
    # This MUST happen in the same step that we append to metadata, or the
    # alignment breaks.
    retriever.faiss.add(new_embeddings)

    # ── Step 4: append to metadata ─────────────────────────────────────────
    retriever.metadata.extend(new_chunks)

    # ── Step 5: rebuild BM25 from the full corpus ──────────────────────────
    # Why rebuild and not append?
    #   BM25's IDF = log((N - df + 0.5) / (df + 0.5)) depends on N (total docs)
    #   and df (per-term doc frequency). Adding a doc changes both. The
    #   rank_bm25 library doesn't expose hooks to update those incrementally,
    #   so we re-init from scratch. Acceptable at our scale.
    retriever.bm25 = bm25_index.build_index(retriever.metadata)

    # ── Step 6: persist to disk ────────────────────────────────────────────
    # If the server restarts, we want the new data to still be there.
    faiss_index.save_index(retriever.faiss, FAISS_INDEX_PATH)
    bm25_index.save_index(retriever.bm25, BM25_PATH)
    _append_to_metadata_file(new_chunks, METADATA_PATH)

    return {
        "documents_added": len(documents),
        "chunks_added": len(new_chunks),
        "total_chunks": len(retriever.metadata),
    }


def _append_to_metadata_file(new_chunks: list[dict], path: Path) -> None:
    """
    Append new chunks to metadata.jsonl.

    Opened in "a" mode = append. Doesn't rewrite the whole file — just
    tacks new lines onto the end. Critical: this MUST match the order
    chunks were added to FAISS, or the alignment invariant breaks.
    """
    with open(path, "a") as f:
        for chunk in new_chunks:
            f.write(json.dumps(chunk) + "\n")
