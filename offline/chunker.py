"""
Splits documents into overlapping chunks for embedding.

WHY do we chunk?
  Embedding models have a max input length (e.g. 512 tokens). Long documents
  must be split. But more importantly, a 10-page paper might only have ONE
  paragraph relevant to a query — embedding the whole paper dilutes the signal.
  Shorter, focused chunks give better retrieval precision.

WHY overlapping chunks?
  If a key sentence sits at the boundary between two chunks, a hard split
  would put half the context in each chunk, degrading both. A 32-token overlap
  ensures boundary content appears fully in at least one chunk.

Strategy used here: sliding window over whitespace-split tokens.
This is the simplest version. A smarter version would use a real tokenizer
(e.g. tiktoken) so chunk_size maps exactly to model tokens.
"""
from pathlib import Path
from typing import Iterator

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CHUNK_SIZE, CHUNK_OVERLAP


def _word_tokenize(text: str) -> list[str]:
    """Split text into whitespace-delimited tokens (our proxy for BPE tokens)."""
    return text.split()


def chunk_text(
    doc_id: str,
    title: str,
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> Iterator[dict]:
    """
    Yield overlapping chunks from a single document.

    Each chunk is a dict with:
      chunk_id  — unique ID: "<doc_id>_chunk_<index>"
      doc_id    — back-reference to the source document
      text      — the actual chunk text (title prepended to first chunk)
      chunk_idx — position of this chunk within the document

    We prepend the title to the first chunk so it carries document-level
    context. Real systems sometimes prepend it to ALL chunks — tradeoff is
    slightly inflated chunk length.
    """
    # Combine title + body. The \n\n separator helps the model see structure.
    full_text = f"{title}\n\n{text}" if title else text
    tokens = _word_tokenize(full_text)

    if not tokens:
        return

    chunk_idx = 0
    start = 0

    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text_str = " ".join(chunk_tokens)

        yield {
            "chunk_id": f"{doc_id}_chunk_{chunk_idx}",
            "doc_id": doc_id,
            "text": chunk_text_str,
            "chunk_idx": chunk_idx,
        }

        chunk_idx += 1

        # Advance by (chunk_size - overlap) so the next chunk re-uses
        # the last `overlap` tokens of this chunk.
        start += chunk_size - overlap

        # Safety: if overlap >= chunk_size we'd loop forever.
        if chunk_size <= overlap:
            raise ValueError(f"chunk_size ({chunk_size}) must be > overlap ({overlap})")


def chunk_corpus(documents: list[dict]) -> list[dict]:
    """
    Chunk an entire corpus of documents.

    Args:
        documents: list of dicts with keys doc_id, title, text

    Returns:
        Flat list of chunk dicts, ready for embedding.
    """
    all_chunks = []
    for doc in documents:
        chunks = list(chunk_text(doc["doc_id"], doc["title"], doc["text"]))
        all_chunks.extend(chunks)

    print(f"Chunked {len(documents)} documents → {len(all_chunks)} chunks "
          f"(avg {len(all_chunks)/len(documents):.1f} chunks/doc)")
    return all_chunks


if __name__ == "__main__":
    # Quick smoke test with a fake document.
    test_docs = [
        {
            "doc_id": "doc_001",
            "title": "Neural Information Retrieval",
            "text": "Dense retrieval uses neural embeddings to represent queries and documents "
                    "in a shared vector space. The similarity between a query and a document "
                    "is measured by the dot product or cosine similarity of their vectors. "
                    "This allows semantic matching beyond exact keyword overlap.",
        }
    ]
    chunks = chunk_corpus(test_docs)
    for c in chunks:
        print(f"  [{c['chunk_id']}] ({len(c['text'].split())} tokens): {c['text'][:80]}...")
