"""Dense retrieval on BEIR SciFact with a sentence-transformers bi-encoder and FAISS.

Usage:
    python scripts/dense_retrieval.py [--data-dir datasets/scifact] [--out results/dense_results.json]
                                      [--model sentence-transformers/all-MiniLM-L6-v2]
"""
import argparse

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from common import doc_text, load_split, save_results, timer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="datasets/scifact")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default="results/dense_results.json")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None, help="e.g. cpu, cuda; default picks automatically")
    args = parser.parse_args()

    corpus, queries = load_split(args.data_dir, args.split)
    doc_ids = list(corpus)
    query_ids = list(queries)
    print(f"Loaded {len(doc_ids)} documents and {len(query_ids)} {args.split} queries")

    model = SentenceTransformer(args.model, device=args.device)
    get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    print(f"Model: {args.model} (dim={get_dim()}, "
          f"max_seq_length={model.max_seq_length}, device={model.device})")

    # Unit-normalized embeddings make inner product equal to cosine similarity.
    with timer("Corpus encoding"):
        doc_emb = model.encode(
            [doc_text(corpus[d]) for d in doc_ids],
            batch_size=args.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)

    with timer("FAISS indexing"):
        # Exact search: the corpus is small (~5k docs), so no approximation is needed.
        index = faiss.IndexFlatIP(doc_emb.shape[1])
        index.add(doc_emb)
    print(f"Index size: {index.ntotal} vectors, {doc_emb.nbytes / 1e6:.1f} MB")

    k = min(args.top_k, len(doc_ids))
    with timer("Query encoding + search"):
        q_emb = model.encode(
            [queries[q] for q in query_ids],
            batch_size=args.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        scores, idx = index.search(q_emb, k)

    results = {
        qid: {doc_ids[j]: float(s) for j, s in zip(idx[row], scores[row]) if j != -1}
        for row, qid in enumerate(query_ids)
    }
    save_results(results, args.out)


if __name__ == "__main__":
    main()
