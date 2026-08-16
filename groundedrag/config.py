"""Central configuration, driven by environment variables so the project
runs the same way locally, in CI, and in Docker."""
from __future__ import annotations
import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    # LLM provider
    anthropic_api_key: str = os.environ.get("ANTHROPIC_API_KEY", "")
    llm_model: str = os.environ.get("LLM_MODEL", "claude-sonnet-5")
    llm_max_tokens: int = _int("LLM_MAX_TOKENS", 1024)

    # Embeddings / vector store
    embedding_model: str = os.environ.get(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    chroma_dir: str = os.environ.get("CHROMA_DIR", ".chroma")
    collection_name: str = os.environ.get("COLLECTION_NAME", "groundedrag_docs")

    # Chunking
    chunk_size: int = _int("CHUNK_SIZE", 800)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 120)

    # Retrieval
    top_k: int = _int("TOP_K", 5)

    # Agent / self-verification loop
    groundedness_threshold: float = _float("GROUNDEDNESS_THRESHOLD", 0.7)
    max_verification_retries: int = _int("MAX_VERIFICATION_RETRIES", 2)


settings = Settings()
