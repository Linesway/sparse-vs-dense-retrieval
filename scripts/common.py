"""Shared helpers for loading BEIR data and writing retrieval results."""
import json
import os
import time
from contextlib import contextmanager

from beir.datasets.data_loader import GenericDataLoader


def load_split(data_dir: str, split: str = "test"):
    """Return (corpus, queries) for a BEIR split.

    corpus:  {doc_id: {"title": str, "text": str}}
    queries: {query_id: str}  (only queries that have relevance labels in `split`)
    """
    corpus, queries, _ = GenericDataLoader(data_folder=data_dir).load(split=split)
    return corpus, queries


def doc_text(doc: dict) -> str:
    """Concatenate title and body, the standard BEIR document representation."""
    title = doc.get("title") or ""
    return f"{title} {doc.get('text') or ''}".strip()


def save_results(results: dict, out_path: str) -> None:
    """Write {query_id: {doc_id: score}} as JSON, the format evaluation.py expects."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f)
    print(f"Saved results for {len(results)} queries to {out_path}")


@contextmanager
def timer(label: str):
    start = time.perf_counter()
    yield
    print(f"[time] {label}: {time.perf_counter() - start:.2f}s")
