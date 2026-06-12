"""
Loads the SciFact dataset from HuggingFace and saves it as JSONL.

SciFact has:
  - corpus: ~5K scientific abstracts (our "documents")
  - queries: ~300 scientific claims (our "questions")
  - qrels:   ground-truth relevance pairs (query_id → doc_id)

We save the corpus as JSONL because it's the simplest flat format to
stream later — one JSON object per line, no memory overhead.
"""
import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_RAW_DIR, DATASET_NAME


def load_and_save_corpus() -> Path:
    """Download SciFact corpus and write to data/raw/corpus.jsonl."""
    # HuggingFace's `datasets` library has BEIR datasets built in.
    # "beir" is a benchmark suite for information retrieval — SciFact is one of them.
    # split="corpus" gives us all documents (not queries).
    print(f"Downloading {DATASET_NAME} corpus from HuggingFace...")
    dataset = load_dataset(f"BeIR/{DATASET_NAME}", "corpus", split="corpus")

    # Make sure the output directory exists.
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_RAW_DIR / "corpus.jsonl"

    with open(output_path, "w") as f:
        # tqdm wraps any iterable and shows a progress bar — useful for long loops.
        for doc in tqdm(dataset, desc="Saving corpus"):
            # Each doc has: _id, title, text, metadata.
            # We keep only what we need to stay lean.
            record = {
                "doc_id": doc["_id"],
                "title": doc["title"],
                "text": doc["text"],
            }
            # json.dumps converts a dict → JSON string. "\n" = one record per line.
            f.write(json.dumps(record) + "\n")

    print(f"Corpus saved: {output_path} ({len(dataset)} documents)")
    return output_path


def load_and_save_queries() -> Path:
    """Download SciFact queries and write to data/raw/queries.jsonl."""
    print(f"Downloading {DATASET_NAME} queries...")
    dataset = load_dataset(f"BeIR/{DATASET_NAME}", "queries", split="queries")

    output_path = DATA_RAW_DIR / "queries.jsonl"
    with open(output_path, "w") as f:
        for query in tqdm(dataset, desc="Saving queries"):
            record = {
                "query_id": query["_id"],
                "text": query["text"],
            }
            f.write(json.dumps(record) + "\n")

    print(f"Queries saved: {output_path} ({len(dataset)} queries)")
    return output_path


def load_and_save_qrels() -> Path:
    """
    Download ground-truth relevance judgments (qrels) for both train and test splits.

    qrels = "query relevance judgments". For each query, we know which
    documents are relevant. This is what lets us compute Recall@K and MRR.
    Score meanings: 0=not relevant, 1=relevant, 2=highly relevant.

    Why save BOTH splits?
      - train qrels: used by people fine-tuning retrieval models on this data
      - test qrels: held-out evaluation set — what BEIR leaderboards use
      We don't train anything ourselves, but evaluating on TEST is the convention
      because it gives numbers comparable to published benchmarks.
    """
    print(f"Downloading {DATASET_NAME} qrels (train + test)...")

    # Loop over both splits and save each to its own file.
    output_paths = []
    for split in ["train", "test"]:
        dataset = load_dataset(f"BeIR/{DATASET_NAME}-qrels", split=split)
        output_path = DATA_RAW_DIR / f"qrels_{split}.jsonl"
        with open(output_path, "w") as f:
            for row in tqdm(dataset, desc=f"Saving qrels ({split})"):
                # CAST IDS TO STRINGS: queries.jsonl and corpus.jsonl use strings,
                # but the HuggingFace qrels splits return ints. Normalize here so
                # all downstream code can assume IDs are strings.
                record = {
                    "query_id": str(row["query-id"]),
                    "doc_id": str(row["corpus-id"]),
                    "score": row["score"],
                }
                f.write(json.dumps(record) + "\n")
        print(f"Qrels {split} saved: {output_path} ({len(dataset)} pairs)")
        output_paths.append(output_path)

    return output_paths[1]  # return test path (the one we'll use for evaluation)


def read_jsonl(path: Path) -> list[dict]:
    """Utility: read a JSONL file back into a list of dicts."""
    with open(path) as f:
        # Strip whitespace and skip blank lines before parsing.
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    load_and_save_corpus()
    load_and_save_queries()
    load_and_save_qrels()
    print("\nAll data loaded and saved.")
