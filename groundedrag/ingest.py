"""Load documents from a folder, chunk them, embed them, and persist them
to a local Chroma collection."""
from __future__ import annotations
import pathlib
from .chunking import chunk_text
from .config import settings

SUPPORTED_EXTENSIONS = {".txt", ".md"}


def _read_pdf(path: pathlib.Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def load_documents(folder: str) -> list[tuple[str, str]]:
    """Returns list of (source_name, raw_text)."""
    docs = []
    for path in sorted(pathlib.Path(folder).rglob("*")):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.append((path.name, path.read_text(encoding="utf-8", errors="ignore")))
        elif path.suffix.lower() == ".pdf":
            docs.append((path.name, _read_pdf(path)))
    return docs


def get_chroma_collection():
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=settings.chroma_dir)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model
    )
    return client.get_or_create_collection(
        name=settings.collection_name, embedding_function=ef
    )


def ingest_folder(folder: str) -> int:
    """Chunks and embeds every supported document in `folder`.
    Returns the number of chunks written."""
    collection = get_chroma_collection()
    documents, metadatas, ids = [], [], []

    for source, text in load_documents(folder):
        for chunk in chunk_text(
            text, source, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap
        ):
            documents.append(chunk.text)
            metadatas.append({"source": chunk.source, "chunk_id": chunk.chunk_id})
            ids.append(f"{chunk.source}::{chunk.chunk_id}")

    if not documents:
        return 0

    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
    return len(documents)


if __name__ == "__main__":
    import sys

    folder = sys.argv[1] if len(sys.argv) > 1 else "sample_docs"
    n = ingest_folder(folder)
    print(f"Ingested {n} chunks from '{folder}' into collection "
          f"'{settings.collection_name}'.")
