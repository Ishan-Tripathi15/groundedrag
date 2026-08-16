"""Simple, dependency-light text chunker.

Splits on paragraph boundaries first, then packs paragraphs into
overlapping windows of roughly `chunk_size` characters. Good enough for
policy docs, wikis, and reports; swap in a tokenizer-aware splitter for
production if you need exact token budgets.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


def chunk_text(text: str, source: str, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    buffer = ""
    for para in paragraphs:
        candidate = f"{buffer}\n\n{para}".strip() if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue

        if buffer:
            chunks.append(Chunk(text=buffer, source=source, chunk_id=len(chunks)))
            # start next buffer with overlap tail of the previous chunk
            tail = buffer[-overlap:] if overlap else ""
            buffer = f"{tail}\n\n{para}".strip() if tail else para
        else:
            # single paragraph longer than chunk_size: hard-split it
            for i in range(0, len(para), chunk_size - overlap):
                piece = para[i : i + chunk_size]
                chunks.append(Chunk(text=piece, source=source, chunk_id=len(chunks)))
            buffer = ""

    if buffer:
        chunks.append(Chunk(text=buffer, source=source, chunk_id=len(chunks)))

    return chunks
