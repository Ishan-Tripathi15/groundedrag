"""Thin wrapper for similarity search, returning a clean list of dicts
instead of Chroma's raw nested-list response shape."""
from __future__ import annotations
from .config import settings
from .ingest import get_chroma_collection


def retrieve(query: str, top_k: int | None = None) -> list[dict]:
    collection = get_chroma_collection()
    result = collection.query(query_texts=[query], n_results=top_k or settings.top_k)

    hits = []
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
        hits.append(
            {
                "rank": i + 1,
                "text": doc,
                "source": meta.get("source"),
                "chunk_id": meta.get("chunk_id"),
                "distance": dist,
            }
        )
    return hits
