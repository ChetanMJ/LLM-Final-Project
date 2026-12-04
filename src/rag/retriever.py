"""Embed text chunks with sentence-transformers and index them with FAISS
for similarity-search-based retrieval.
"""
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def embed_chunks(chunks: list[str], model: SentenceTransformer) -> np.ndarray:
    """Encode `chunks` into a (len(chunks), dim) float32 numpy array.

    TODO:
      1. Call model.encode(chunks, show_progress_bar=True, convert_to_numpy=True).
      2. Cast to np.float32 (FAISS requires float32) and return.
    """
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    return embeddings.astype(np.float32)


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Build a flat (exact) L2 similarity FAISS index over `embeddings`.

    TODO:
      1. index = faiss.IndexFlatL2(embeddings.shape[1])
      2. index.add(embeddings)
      3. Return index.
    """
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index


def save_index(index: faiss.Index, metadata: list[dict], index_dir: str) -> None:
    """Persist the FAISS index and parallel chunk metadata to `index_dir`.

    TODO:
      1. os.makedirs(index_dir, exist_ok=True)
      2. faiss.write_index(index, os.path.join(index_dir, "index.faiss"))
      3. Write `metadata` (one JSON object per line, same order as the
         embeddings that were added to the index) to
         os.path.join(index_dir, "metadata.jsonl").
    """
    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, "index.faiss"))

    with open(os.path.join(index_dir, "metadata.jsonl"), "w") as f:
        for item in metadata:
            f.write(json.dumps(item) + "\n")


def load_index(index_dir: str) -> tuple[faiss.Index, list[dict]]:
    """Load a FAISS index + its parallel chunk metadata from `index_dir`.

    TODO:
      1. index = faiss.read_index(os.path.join(index_dir, "index.faiss"))
      2. Read metadata.jsonl back into a list of dicts (json.loads each line).
      3. Return (index, metadata).
    """
    index = faiss.read_index(os.path.join(index_dir, "index.faiss"))

    with open(os.path.join(index_dir, "metadata.jsonl")) as f:
        metadata = [json.loads(line) for line in f]

    return index, metadata


def retrieve(query: str, index: faiss.Index, metadata: list[dict], model: SentenceTransformer, k: int = 5, doc_name: str | None = None) -> list[dict]:
    """Return the top-`k` chunks (with metadata) most similar to `query`.

    If `doc_name` is given, results are restricted to chunks from that filing
    only (searches the whole index first, then filters, since a flat index
    has no native per-document scoping -- cheap at this corpus size).
    """
    query_embedding = embed_chunks([query], model)
    search_k = index.ntotal if doc_name is not None else k
    distances, indices = index.search(query_embedding, search_k)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        if idx == -1:
            continue
        if doc_name is not None and metadata[idx]["doc_name"] != doc_name:
            continue
        results.append({**metadata[idx], "distance": float(dist)})
        if len(results) >= k:
            break

    return results
