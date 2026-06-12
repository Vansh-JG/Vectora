from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"

FAISS_INDEX_PATH = DATA_PROCESSED_DIR / "faiss.index"
METADATA_PATH = DATA_PROCESSED_DIR / "metadata.jsonl"
BM25_PATH = DATA_PROCESSED_DIR / "bm25.pkl"

# ── Embedding model ────────────────────────────────────────────────────────
# BGE-large (1024-dim) — consistently near the top of the MTEB leaderboard.
# Boosted R@1 by ~30% over all-MiniLM-L6-v2 on this corpus.
# For a fast/small alternative: "all-MiniLM-L6-v2" with EMBEDDING_DIM=384.
# Changing the model requires re-running the offline pipeline (FAISS dims differ).
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
EMBEDDING_DIM = 1024

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE = 256        # tokens per chunk (not characters — model tokens)
CHUNK_OVERLAP = 32      # tokens of overlap between consecutive chunks

# ── Retrieval ──────────────────────────────────────────────────────────────
DENSE_TOP_K = 100       # how many candidates to fetch from FAISS
SPARSE_TOP_K = 100      # how many candidates to fetch from BM25
RERANK_TOP_N = 10       # final results after reranking

# ── Hybrid fusion ──────────────────────────────────────────────────────────
# RRF constant — higher k = smoother rank fusion, less sensitive to outliers.
# 60 is the standard default from the original RRF paper.
RRF_K = 60

# ── Reranker model ─────────────────────────────────────────────────────────
# Cross-encoders score (query, passage) pairs directly — much more accurate
# than bi-encoders but slower (can't precompute). We use them only on top-K.
#
# EMPIRICAL FINDING on this corpus (BEIR/SciFact, biomedical abstracts):
#   No reranker beats both rerankers we tried. Domain mismatch hurts:
#   the rerankers below were trained on MS MARCO (general web passages),
#   not biomedical text.
#
# Recorded numbers (R@1 / MRR / latency per query on 300-query test set):
#   hybrid only (no rerank):           0.616 / 0.724 /   <1ms   ← best
#   ms-marco-MiniLM-L-6-v2 (22M):      0.568 / 0.673 / 1375ms
#   BAAI/bge-reranker-base (278M):     0.538 / 0.651 / 6240ms  ← bigger, but worse!
#
# Keeping ms-marco-MiniLM-L-6-v2 because it's the least bad option and fast.
# For a biomedical-specific upgrade: try "ncbi/MedCPT-Cross-Encoder".
# Or disable rerank entirely for this corpus — recommended for best metrics.
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Dataset ────────────────────────────────────────────────────────────────
DATASET_NAME = "scifact"   # beir dataset: scientific claim retrieval
