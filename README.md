# Sparse vs. Dense Retrieval on BEIR SciFact

A head-to-head comparison of a classic **sparse** retriever (BM25) and a **dense** bi-encoder retriever
(`all-MiniLM-L6-v2` + FAISS) on [SciFact](https://github.com/allenai/scifact), a scientific
claim-verification dataset from the [BEIR](https://github.com/beir-cellar/beir) benchmark.

Each retriever returns the top 100 abstracts for each of the 300 test claims, and both are scored with the
same standard BEIR evaluation (nDCG, Recall, MAP, MRR).

## Results

SciFact test split: 300 queries over 5,183 documents. Bold marks the better score.

| Metric      | BM25 (sparse) | MiniLM + FAISS (dense) |
|-------------|:-------------:|:----------------------:|
| nDCG@10     | **0.652**     | 0.645                  |
| nDCG@100    | 0.676         | **0.677**              |
| MRR@10      | **0.619**     | 0.605                  |
| MAP@10      | **0.607**     | 0.596                  |
| Recall@10   | 0.774         | **0.783**              |
| Recall@100  | 0.873         | **0.925**              |

| Cost (CPU, single run)        | BM25        | Dense                                |
|-------------------------------|-------------|--------------------------------------|
| Indexing                      | 0.4 s       | 62 s (encoding 5,183 docs) + <0.01 s FAISS |
| Retrieval, all 300 queries    | 3.6 s       | 0.5 s (encode + exact search)        |
| Index size                    | in-memory token lists | 8.0 MB (5,183 × 384 float32) |
| Model download                | none        | ~90 MB                               |

### Discussion

**The two are close on ranking quality, but dense retrieval wins clearly on recall.** BM25 is slightly
better at putting the single best abstract near the top (nDCG@10, MRR@10). The dense retriever finds more
of the relevant abstracts overall: Recall@100 is 0.925 against 0.873, so it misses about 40% fewer.

**Why BM25 holds up so well here.** SciFact claims and the abstracts that support them share precise
technical vocabulary: gene and protein names, drug names, numbers. An exact match on a rare term like
"TNF-α" or "CRISPR" carries a lot of signal, and BM25's IDF weighting rewards it. `all-MiniLM-L6-v2` is a
small general-domain model trained mostly on web and Q&A text. It has never been tuned on biomedical
language, and its tokenizer splits rare scientific terms into subword pieces. It also truncates documents
at 256 word pieces, so the end of a long abstract is never seen. This matches the BEIR paper's central
finding that dense retrievers often fail to beat BM25 out of domain.

**Why dense wins on recall.** Some claims are paraphrases of their evidence ("reduces risk" against "lower
incidence", for example). These share few exact terms, so BM25 scores them low, while the embedding
model can still place them close together. That shows up deeper in the ranking, at Recall@100.

**Trade-offs.**
- **Speed:** BM25 indexes in under a second on a CPU. Dense indexing needs a neural forward pass over
  every document, about 150x slower here, and becomes a real cost at scale without a GPU. At query time
  the order flips: one batched matrix multiply in FAISS beats scoring every document per query with
  `rank-bm25`, a pure-Python implementation. An inverted-index engine such as Lucene/Pyserini would make
  BM25 queries much faster too.
- **Memory:** dense indexes cost `n_docs × dim × 4` bytes (8 MB here, but about 1.5 GB per million
  documents at 384 dimensions). The model also has to be loaded. BM25 needs only the term statistics.
- **Robustness:** BM25 has no training data, so nothing can shift out of domain, and it handles unseen
  terms gracefully. Dense quality depends heavily on how well the training domain matches the corpus.
- **For RAG:** the results suggest a **hybrid** (fusing BM25 and dense scores, for example with
  reciprocal rank fusion), or dense first-stage retrieval followed by a cross-encoder reranker. That
  combines dense's recall with BM25's precision on exact terms.

## Project structure

```
.
├── evaluation.py              # Standard BEIR evaluation script (provided, unmodified)
├── requirements.txt
├── scripts/
│   ├── common.py              # Data loading, document formatting, result saving, timing
│   ├── download_data.py       # Downloads SciFact into datasets/scifact
│   ├── sparse_retrieval.py    # BM25 (rank-bm25): index corpus, retrieve top-100 per query
│   └── dense_retrieval.py     # MiniLM embeddings + FAISS exact inner-product search
├── datasets/                  # (created by download_data.py, gitignored)
└── results/                   # (created by the retrievers, gitignored)
```

### Implementation notes

- **Documents** are represented as `title + " " + text`, the BEIR convention.
- **BM25:** `BM25Okapi` with `k1=1.5`, `b=0.75`, lowercase `\w+` tokenization and no stemming or stopword
  removal. The top 100 are picked with `argpartition` rather than a full sort.
- **Dense:** embeddings are L2-normalized, so FAISS `IndexFlatIP` (inner product) equals cosine similarity.
  The search is exact (brute force). That is appropriate for about 5k documents; at millions of documents
  you'd switch to an approximate index such as IVF or HNSW.
- **Output format:** `{query_id: {doc_id: score}}` JSON for the `test` split, as `evaluation.py` expects.

## Setup and usage

Requires Python 3.10+. Tested on Python 3.14, CPU only.

```bash
# 1. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Download SciFact (~3 MB) into datasets/scifact
python scripts/download_data.py

# 3. Run the retrievers (writes results/sparse_results.json and results/dense_results.json)
python scripts/sparse_retrieval.py
python scripts/dense_retrieval.py   # downloads all-MiniLM-L6-v2 on first run

# 4. Evaluate
python evaluation.py datasets/scifact results/sparse_results.json
python evaluation.py datasets/scifact results/dense_results.json
```

Both retrievers take `--data-dir`, `--out` and `--top-k`. `sparse_retrieval.py` also takes `--k1` and
`--b`, and `dense_retrieval.py` takes `--model`, `--batch-size` and `--device`. Run any script with `-h`
for details.

`evaluation.py` reports nDCG, MAP, Recall and Precision. The MRR figures above come from BEIR's
`EvaluateRetrieval.evaluate_custom(qrels, results, [10, 100], metric="mrr")`.

## References

- Robertson, S. E., & Spärck Jones, K. (1976). Relevance weighting of search terms. *JASIS*.
- Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. *EMNLP*.
- Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*.
- Thakur, N., et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information
  Retrieval Models. *NeurIPS Datasets and Benchmarks*.
- Wadden, D., et al. (2020). Fact or Fiction: Verifying Scientific Claims. *EMNLP*.

`evaluation.py` and the original task description come from the R2L Lab onboarding quiz.
