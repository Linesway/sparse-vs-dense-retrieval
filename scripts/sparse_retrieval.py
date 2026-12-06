"""Sparse retrieval on BEIR SciFact with BM25 (Okapi).

Usage:
    python scripts/sparse_retrieval.py [--data-dir datasets/scifact] [--out results/sparse_results.json]
"""
import argparse
import re

import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from common import doc_text, load_split, save_results, timer

TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenization; keeps numbers and hyphen-split parts of gene/protein names."""
    return TOKEN_RE.findall(text.lower())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="datasets/scifact")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default="results/sparse_results.json")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--k1", type=float, default=1.5, help="BM25 term-frequency saturation")
    parser.add_argument("--b", type=float, default=0.75, help="BM25 length normalization")
    args = parser.parse_args()

    corpus, queries = load_split(args.data_dir, args.split)
    doc_ids = list(corpus)
    print(f"Loaded {len(doc_ids)} documents and {len(queries)} {args.split} queries")

    with timer("BM25 indexing"):
        tokenized_corpus = [tokenize(doc_text(corpus[d])) for d in doc_ids]
        bm25 = BM25Okapi(tokenized_corpus, k1=args.k1, b=args.b)

    results = {}
    k = min(args.top_k, len(doc_ids))
    with timer("BM25 retrieval"):
        for qid, query in tqdm(queries.items(), desc="Retrieving"):
            scores = bm25.get_scores(tokenize(query))
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top])]
            results[qid] = {doc_ids[i]: float(scores[i]) for i in top}

    save_results(results, args.out)


if __name__ == "__main__":
    main()
