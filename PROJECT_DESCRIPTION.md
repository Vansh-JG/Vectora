# Vectora — Explained for Anyone

This document explains the entire project in plain English. No prior knowledge of programming or machine learning is assumed. Every concept is introduced as it's needed.

If you've ever wondered what's actually happening when you type something into Google and get back the right answer in a fraction of a second — this project is a working example of that machinery, scaled down small enough to understand end-to-end.

---

## Part 1: The problem

Suppose you have 5,000 scientific articles and someone asks: *"Does BRCA1 mutation increase breast cancer risk?"*

You need to:
1. Find which articles, among the 5,000, actually talk about that
2. Put the most relevant one at the top

That's it. That's the whole problem. It's called **information retrieval**, and it's one of the oldest unsolved problems in computer science — "unsolved" because every solution is a tradeoff between speed, accuracy, and complexity.

A naive solution would be: "go read all 5,000 articles and pick the best ones." That works, but it takes a human a week. We want it done in less than a second. So we need cleverness.

---

## Part 2: Two old ideas

There are two classical approaches to this problem, both useful, both with weaknesses.

### Idea 1: Match the words

Look at the query "Does BRCA1 mutation increase breast cancer risk?" and find articles that contain those words. An article that says "BRCA1 mutation breast cancer risk" five times is probably more relevant than one that mentions "BRCA1" once.

The math behind this is called **BM25** (short for "Best Matching 25" — a number that's stuck around since 1994). BM25 scores articles by:

- **How often query words appear** in each article
- **How rare those words are** across all articles (rare words matter more — "BRCA1" is a stronger signal than "the")
- **How long the article is** (longer articles naturally contain more words, so we normalize)

BM25 is the engine behind Elasticsearch, Lucene, and most search engines through the 2000s. It still works extremely well.

**Strength**: It's fast, predictable, and unbeatable when the user uses exact terms.

**Weakness**: It only knows about exact words. If you search for "automobile accident" it won't find an article titled "car crash" — different words, same meaning, but BM25 has no way to know that.

### Idea 2: Match the meaning

In 2018 onwards, a new approach took over. A type of neural network called a **transformer** can read a sentence and produce a list of numbers — typically 384 or 1024 of them — that represents its **meaning**.

These number lists are called **embeddings** or **vectors**.

The magic property: sentences with similar meanings produce similar number lists. So:

- "Automobile accident" → [0.12, -0.05, 0.88, ...]
- "Car crash" → [0.11, -0.04, 0.87, ...]
- "Cooking instructions" → [0.91, 0.02, -0.45, ...]

The first two are nearly identical (the AI understands they mean the same thing). The third is completely different.

To search this way:
1. Convert the query into a vector
2. Convert every document into a vector
3. Find the documents whose vectors are most similar to the query's vector
4. Return them in order of similarity

This is called **dense vector search** or **semantic search**. It's the technology behind modern question-answering systems and the retrieval step in any system that "looks things up" intelligently.

**Strength**: Understands meaning, paraphrasing, synonyms. Works even when the user doesn't know the exact terms.

**Weakness**: Can miss exact matches that BM25 nails — particularly for product names, proper nouns, and rare technical terms.

### The insight

Each approach is good where the other is weak. So you do both, then combine the results. That's called **hybrid retrieval**, and it consistently outperforms either method alone. That's what Vectora does.

---

## Part 3: The two halves of the system

Vectora has a clear split between work that's done **once, ahead of time** and work that's done **every time a user searches**.

```
ONCE, AHEAD OF TIME (the "offline" half):
  Take 5,000 articles → break them into pieces → analyze each piece →
  build two databases that make future searches fast.

EVERY TIME A USER SEARCHES (the "online" half):
  Take the question → use the two databases to find candidates →
  refine the order → return the best answers.
```

The reason for the split: building those databases is slow (about 12 minutes for our 5,000 articles). Doing that work for every single search would be unusable. So we do it once, save the result to disk, and reuse it forever.

---

## Part 4: The offline half — building the search engine

### Step 1: Get some data

We use a dataset called **SciFact** — 5,183 scientific paper abstracts on topics like medicine, biology, genetics. It comes with **ground truth labels**: for each of 300 sample queries, we know exactly which articles are the "right answers." This will matter later when we evaluate.

The data is downloaded automatically from a public source called HuggingFace.

### Step 2: Break articles into chunks

The AI models we'll use have a maximum input length — they can read about 380 words at a time. A scientific article can be thousands of words. So we have to split each article into smaller pieces called **chunks**.

But it's not just a length limit. There's a deeper reason to chunk: focus.

Imagine an article that covers ten different topics across ten paragraphs. If we represent the whole article as one "meaning vector," that vector tries to capture everything — and ends up being a vague average. When someone asks about a very specific topic, the vague-average vector might not be a great match.

If instead we chunk the article into ten focused pieces, each chunk's vector represents one specific topic. Now the search can find the *exact paragraph* that answers the question.

The chunks overlap by a few dozen words to ensure that a sentence which falls at the boundary between two chunks isn't cut in half. Think of it like cutting bread into slices but having the slices share some crust — nothing gets lost at the edges.

After chunking our 5,183 articles, we have **7,295 chunks**. The longer articles produced more chunks.

### Step 3: Generate embeddings (meaning vectors)

This is the slowest step. We take each of the 7,295 chunks and feed them through an AI model — specifically, a 335-million-parameter model called **BGE-large**. The model reads each chunk and outputs 1,024 numbers that represent its meaning.

After this step we have a giant table: 7,295 rows × 1,024 columns. Each row is one chunk. Each row of numbers captures what that chunk is "about" in a way the computer can compare mathematically.

### Step 4: Build the dense index (FAISS)

Now we have 7,295 vectors. When someone searches, we need to quickly find the vectors most similar to the query's vector.

The naive way: compare the query vector against all 7,295 stored vectors, one by one. That works at 5,000 documents. It would be too slow at 5 million.

So we use a tool called **FAISS** (Facebook AI Similarity Search). FAISS takes our 7,295 vectors and stores them in a clever data structure optimized for fast similarity lookups. At our scale we use the simplest version (`IndexFlatIP`) which is exact — guaranteed to find the truly most similar vectors. At enormous scale you'd use more advanced versions that trade tiny accuracy losses for huge speed gains.

The result is saved to disk as `faiss.index` — about 30 MB.

### Step 5: Build the sparse index (BM25)

We separately tokenize all 7,295 chunks (split them into individual words, lowercase everything, strip punctuation) and feed those tokenized chunks to a BM25 library. It pre-computes statistics about how often each word appears overall and per-chunk, so that future queries can be scored quickly.

The result is saved as `bm25.pkl` — about 8 MB.

### Step 6: Save the chunk text

FAISS only stores numbers. BM25 only stores word statistics. Neither knows the actual text of the chunks. So we save a third file — `metadata.jsonl` — that contains one record per chunk:

```
{"chunk_id": "doc_001_chunk_0", "doc_id": "doc_001", "text": "..."}
{"chunk_id": "doc_001_chunk_1", "doc_id": "doc_001", "text": "..."}
...
```

This is the bridge. When FAISS says "the best match is chunk number 42," we look at line 42 of metadata.jsonl to get the actual readable text.

**Critical detail**: position 42 in FAISS, line 42 in metadata.jsonl, and item 42 in BM25 must all refer to the same chunk. If they ever get out of order, search results would be garbled — but silently, which is the worst kind of bug. The offline pipeline guarantees they all stay in sync by chunking once into a single list and feeding that exact list, in order, to all three.

### Result of the offline pipeline

```
data/processed/
├── faiss.index       (30 MB — the dense vector search index)
├── bm25.pkl          (8 MB — the keyword search index)
└── metadata.jsonl    (8 MB — the readable chunk text + IDs)
```

That's the search engine. Three files on disk, ready to use.

---

## Part 5: The online half — answering a query

Now someone types a question. Here's exactly what happens:

### Step 1: Convert the query to a vector

The same AI model that processed all the chunks now processes the query. The query becomes a 1,024-number vector.

(For one technical model called BGE, queries need a small instructional prefix added — "Represent this sentence for searching relevant passages:" — because that's how the model was trained. The system handles this automatically.)

### Step 2: Dense search (find similar meanings)

We hand the query vector to FAISS and ask: "give me the 100 chunks whose vectors are most similar to this one." FAISS responds in about a millisecond with 100 chunk IDs and their similarity scores.

### Step 3: Sparse search (find matching words)

Independently, we tokenize the query into words, hand them to BM25, and ask: "give me the 100 chunks with the highest BM25 score for these words." BM25 responds in about 50 milliseconds.

Now we have two ranked lists of 100 chunks each. They overlap but disagree — that's the whole point.

### Step 4: Fuse the two lists

Now the question is: how do you combine two ranked lists into one?

You could average their scores. But BM25 scores can be anywhere from 0 to 20+, while dense similarity scores are between -1 and 1. The BM25 number would dominate just by being bigger.

You could normalize the scores into the same range. But how? Different queries produce different score distributions, and any normalization is a guess.

We use a simpler, more elegant approach: **Reciprocal Rank Fusion (RRF)**. The idea is to **ignore the actual scores and look only at the ranks**.

For each chunk that appears in either list, we compute a "fusion score" using the formula:

```
fusion_score = 1 / (60 + rank_in_dense_list) + 1 / (60 + rank_in_sparse_list)
```

If a chunk appears in both lists, both terms count. If it appears in only one list, the other term is zero. Chunks that rank high in both lists win.

The number 60 is a smoothing constant from a research paper that introduced RRF. Higher numbers smooth out the top of the list; lower numbers make the very top ranks count more. 60 is the standard default and works well.

After this fusion we have one ranked list of unique chunks — anywhere from 100 to 200 of them.

### Step 5: Optional — reranking

The fused list is good. But the order can still be noisy. We have an optional final step: **reranking**.

We take the top candidates and run them through a different kind of AI model called a **cross-encoder**. Unlike the embedding model (which encodes the query and documents *separately*), a cross-encoder takes the query and ONE document together as a single input and produces a single relevance score.

This is much more accurate per pair (the model literally compares them token by token) but also much slower — we can't precompute anything; the model must run live on every query/document pair.

The strategy is the funnel:

- Step 2 + 3 (fast retrieval): cast a wide net, get 200 candidates
- Step 5 (slow but accurate reranking): refine the order of just those 200

This way we get cross-encoder quality at fast-retrieval speeds.

The reranker outputs a new score for each candidate, and we sort by that.

### Step 6: Deduplicate by document

Multiple chunks from the same article might appear in the top results. From a user's perspective, that's the same answer showing up twice. So we keep only the highest-scoring chunk per article and skip the rest.

### Step 7: Return the top N

After dedupe we take the top 5 or 10 (configurable) and return them.

### Result

```
User asks: "Does BRCA1 increase breast cancer risk?"
2 seconds later:
  #1  Article 2015126  — Management of women with genetic predisposition for breast cancer
  #2  Article 20280410 — Common BRCA2 variant and breast cancer risk
  #3  Article 17088791 — Common BRCA1 variants and breast/ovarian cancer susceptibility
  ...
```

Each result comes with:
- The article ID
- The chunk's text
- The reranker's confidence score
- The original dense and sparse ranks (so you can see *why* this result was returned)

---

## Part 6: How do we know it works?

This is the part most casual "search engines" skip, and it's the most important part.

We had **ground truth labels** in the SciFact dataset — for 300 queries, we know which articles are the right answers. So we can run our system against all 300 queries and ask: "did we put the right answers in the top 10? In the top 1?"

We measure two things:

### Recall@K

For each query, ask: "of the truly relevant articles, what fraction did we find in our top K results?"

- Recall@10 = 0.80 means we found 80% of the right answers in the top 10
- Recall@1 = 0.60 means our very first result was right 60% of the time

### Mean Reciprocal Rank (MRR)

For each query, ask: "where in our results did the first correct answer appear?"

- If the first correct result was at position 1: score = 1.0
- At position 2: score = 0.5
- At position 5: score = 0.2
- Not in our list at all: score = 0

We average this across all 300 queries. Higher MRR means the system puts correct answers at the top, not buried.

### Results

We measured four configurations and compared them:

| Configuration | Recall@1 | Recall@10 | MRR |
|---|---|---|---|
| Dense only | 0.606 | 0.873 | 0.714 |
| Sparse only (BM25) | 0.515 | 0.767 | 0.630 |
| Hybrid (both, fused) | 0.616 | 0.826 | 0.724 |
| Hybrid + Rerank | 0.568 | 0.819 | 0.673 |

Reading this table:

- **Sparse alone** (BM25, the classical method) is the weakest. Pure keyword matching has known limits.
- **Dense alone** (embeddings) is much better — about 18% improvement in Recall@1.
- **Hybrid** beats either alone. Combining both methods adds about another 2%.
- **Reranking actually hurt us here.** This was unexpected. Investigation showed why: the available reranker was trained on web pages, but our dataset is biomedical research papers — a domain mismatch. A reranker trained on scientific text would likely restore the expected improvement.

That last finding is a real lesson in machine learning systems: more complexity doesn't always help. You have to measure.

---

## Part 7: Putting a face on it

Once the retrieval engine works, we wrap it in a web server so anyone can use it.

### The API

The server exposes four endpoints (URLs that accept and return data):

- **POST /search** — Submit a query, get back ranked results
- **POST /ingest** — Add new documents to the index
- **POST /evaluate** — Run the evaluation
- **GET /health** — Check that the server is alive

Other programs can use the system by sending requests to these URLs. Many programs in the world today communicate this way — it's called a REST API.

### The browser interface

There's also a simple web page that talks to the API. You can type a query in a text box, click search, and see results below. The interface shows:

- The chunk text
- The article ID
- The reranker score (colored green if confident, red if uncertain)
- The original dense rank and sparse rank (useful for understanding *why* a result appeared)

Visit http://127.0.0.1:8000/ui/ once the server is running.

### Live document ingestion

The `/ingest` endpoint lets you add new documents to the live system. Send a document, and within seconds it's searchable. The system:

1. Chunks the new document
2. Generates its embeddings
3. Appends them to the dense index
4. Rebuilds the BM25 index (because BM25's statistics depend on the entire corpus and have to be recomputed)
5. Saves everything to disk so the new documents survive a server restart

This makes Vectora more than a research demo — it's a working search system that grows with your data.

---

## Part 8: What this project teaches

Even though Vectora is small enough to run on a laptop, it contains every concept needed to understand modern production search systems:

- **Offline/online split** — the right architecture for any system with expensive precomputation
- **Multiple complementary methods** — combining old and new approaches beats picking one
- **Rank-based fusion** — a robust way to combine results from different scoring systems
- **Funnel pattern** — fast wide search, then slow narrow refinement
- **Evaluation as the source of truth** — opinions don't matter; metrics do
- **Domain matters** — a model that's great on one kind of text might not transfer to another

The system can be the foundation for many things: a personal note search, a code search tool, the retrieval layer of a chatbot that grounds its answers in your documents, a tool for searching legal contracts, an internal documentation finder, and on.

The architecture — chunk, embed, index, retrieve, fuse, rerank, dedupe — is the same. Only the data changes.

---

## Part 9: Trying it yourself

If you want to use Vectora, the README has the setup instructions. The short version:

1. Install Python and create a virtual environment
2. Install the dependencies
3. Run the offline pipeline (about 12 minutes — only once)
4. Start the server
5. Open the browser interface and search

There's no account, no cloud account, no API key needed. Everything runs locally on your machine. The dataset downloads automatically the first time. After that, the system works offline.

If you want to search your own documents instead of scientific abstracts, you can either:
- Use the `/ingest` endpoint to add documents one at a time
- Or modify the data loader to read from your own files and rebuild from scratch

The same architecture works the same way, regardless of what's in the corpus.
