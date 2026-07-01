"""
embed_and_store.py -- Stage 4 of the Code-Aware RAG system.

Responsible for:
  1. Loading a code-specific embedding model (sentence-transformers).
  2. Building embedding text that combines chunk metadata + source code.
  3. Batch-encoding all chunks into dense vectors.
  4. Storing embeddings + metadata in a persistent ChromaDB collection.

This module does NOT implement retrieval or question-answering -- that is
Stage 5.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import chromadb

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level model cache
# ---------------------------------------------------------------------------
_EMBEDDING_MODEL: Any = None          # SentenceTransformer instance
_EMBEDDING_MODEL_NAME: str = ""       # name that was actually loaded


# ---------------------------------------------------------------------------
# 1. load_embedding_model
# ---------------------------------------------------------------------------

def load_embedding_model() -> Any:
    """Load and cache a sentence-transformer embedding model.

    Attempts to load ``jinaai/jina-embeddings-v2-base-code`` first
    (code-specialised, 768-dim).  If that fails for any reason, falls back
    to ``all-MiniLM-L6-v2`` (generic, 384-dim) and logs a warning.

    Returns:
        A ``SentenceTransformer`` model instance, ready for ``.encode()``.

    Notes:
        The model is cached at module level so that repeated calls return
        the same instance without reloading.
    """
    global _EMBEDDING_MODEL, _EMBEDDING_MODEL_NAME

    if _EMBEDDING_MODEL is not None:
        return _EMBEDDING_MODEL

    from sentence_transformers import SentenceTransformer

    primary_model = "jinaai/jina-embeddings-v2-base-code"
    fallback_model = "all-MiniLM-L6-v2"

    try:
        logger.info("Loading embedding model: %s ...", primary_model)
        _EMBEDDING_MODEL = SentenceTransformer(
            primary_model, trust_remote_code=True
        )
        _EMBEDDING_MODEL_NAME = primary_model
        logger.info("Successfully loaded %s.", primary_model)
    except Exception as exc:
        logger.warning(
            "Failed to load code-specific model '%s': %s. "
            "Falling back to generic model '%s'.  "
            "Retrieval quality for code queries may be reduced.",
            primary_model,
            exc,
            fallback_model,
        )
        _EMBEDDING_MODEL = SentenceTransformer(fallback_model)
        _EMBEDDING_MODEL_NAME = fallback_model

    return _EMBEDDING_MODEL


def get_loaded_model_name() -> str:
    """Return the name of the embedding model that was actually loaded.

    Returns:
        Model name string, or ``""`` if no model has been loaded yet.
    """
    return _EMBEDDING_MODEL_NAME


# ---------------------------------------------------------------------------
# 2. build_embedding_text
# ---------------------------------------------------------------------------

def build_embedding_text(chunk: Any) -> str:
    """Construct the text that will be embedded for a given chunk.

    The text combines (in order):
      1. ``chunk_type`` and ``name`` (e.g. ``"function calculate_total"``).
      2. ``parent_class`` if present.
      3. ``docstring_or_comment`` if present.
      4. Full ``source_code``.

    This combination is deliberate: embedding the name and docstring
    alongside the code improves retrieval for natural-language questions.

    Parameters:
        chunk: A ``CodeChunk`` dataclass instance (from Stage 3).

    Returns:
        A single string to be passed to the embedding model.
    """
    parts: list[str] = []

    # 1. Type + name header
    parts.append(f"{chunk.chunk_type} {chunk.name}")

    # 2. Parent class context
    if chunk.parent_class:
        parts.append(f"in class {chunk.parent_class}")

    # 3. Docstring / comment
    if chunk.docstring_or_comment:
        parts.append(chunk.docstring_or_comment)

    # 4. Full source code
    parts.append(chunk.source_code)

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. embed_chunks
# ---------------------------------------------------------------------------

def embed_chunks(chunks: list[Any], batch_size: int = 32) -> list[dict]:
    """Generate embedding vectors for all chunks in batches.

    Parameters:
        chunks:     A list of ``CodeChunk`` instances from Stage 3.
        batch_size: Number of chunks to encode per batch (default 32).

    Returns:
        A list of dictionaries, each containing all original chunk fields
        plus an ``"embedding"`` key holding the vector as a ``list[float]``.
    """
    model = load_embedding_model()

    # Build embedding texts for all chunks.
    texts = [build_embedding_text(c) for c in chunks]

    # Batch-encode in one call (sentence-transformers handles internal
    # batching via batch_size parameter).
    logger.info(
        "Encoding %d chunks with batch_size=%d ...", len(texts), batch_size
    )
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    results: list[dict] = []
    for chunk, embedding in zip(chunks, embeddings):
        entry = asdict(chunk)
        entry["embedding"] = embedding.tolist()
        results.append(entry)

    return results


# ---------------------------------------------------------------------------
# 4. store_in_chromadb
# ---------------------------------------------------------------------------

def store_in_chromadb(
    embedded_chunks: list[dict],
    collection_name: str,
    persist_directory: str = "./chroma_db",
) -> None:
    """Store embedded chunks in a persistent ChromaDB collection.

    Uses **upsert** semantics: if a chunk with the same ``chunk_id``
    already exists, it is updated in place.  This is safe because
    Stage 3's chunk IDs are deterministic (SHA-256 of path + line range).
    Re-running the pipeline on the same repo will refresh existing data
    rather than duplicating it.

    Parameters:
        embedded_chunks:   A list of dicts from :func:`embed_chunks`.
        collection_name:   Name for the ChromaDB collection (typically
                           the repository name).
        persist_directory: Path to the on-disk ChromaDB database
                           (default ``"./chroma_db"``).

    Notes:
        - Embeddings are passed explicitly; ChromaDB's default embedding
          function is NOT used.
        - ``None`` metadata values are converted to the string ``"none"``
          because ChromaDB does not support ``None`` in metadata.
    """
    from db_client import get_chroma_client
    client = get_chroma_client(persist_directory)

    # get_or_create avoids errors on repeat runs.
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # ChromaDB supports batched upsert.  We chunk into groups of 100
    # to stay within safe limits.
    BATCH = 100
    for start in range(0, len(embedded_chunks), BATCH):
        batch = embedded_chunks[start : start + BATCH]

        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        for entry in batch:
            ids.append(entry["chunk_id"])
            embeddings.append(entry["embedding"])
            documents.append(entry["source_code"])

            meta = {
                "relative_path": entry["relative_path"],
                "language": entry["language"],
                "chunk_type": entry["chunk_type"],
                "name": entry["name"],
                "parent_class": entry["parent_class"] if entry["parent_class"] is not None else "none",
                "start_line": entry["start_line"],
                "end_line": entry["end_line"],
                "docstring_or_comment": entry["docstring_or_comment"] if entry["docstring_or_comment"] is not None else "none",
            }
            metadatas.append(meta)

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    logger.info(
        "Upserted %d chunks into collection '%s' (%s).",
        len(embedded_chunks),
        collection_name,
        persist_directory,
    )

    # Phase 3a: Build and save the BM25 index for Hybrid Search
    from bm25_utils import build_and_save_bm25_index
    build_and_save_bm25_index(embedded_chunks, collection_name, persist_directory)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """Full pipeline: clone -> discover -> parse -> extract -> embed -> store."""
    # Configure logging so info/warning messages are visible.
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    from repo_ingest import clone_repository, discover_source_files, RepoCloneError
    from ast_parser import parse_file
    from chunk_extractor import extract_chunks_for_repo, validate_chunks

    parser = argparse.ArgumentParser(
        description="Stage 4 -- Embed code chunks and store in ChromaDB.",
    )
    parser.add_argument(
        "github_url",
        help="Public GitHub repository URL.",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help="Destination directory for the clone.",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["python", "javascript", "typescript"],
        help="Languages to discover (default: python javascript typescript).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size (default: 32).",
    )
    parser.add_argument(
        "--chroma-dir",
        default="./chroma_db",
        help="ChromaDB persist directory (default: ./chroma_db).",
    )
    args = parser.parse_args()

    repo_name = args.github_url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    dest_dir = args.dest or str(Path("cloned_repos") / repo_name)

    # ---- Stage 1: Clone ----
    print(f"[..]  Cloning {args.github_url} -> {dest_dir} ...")
    try:
        local_path = clone_repository(args.github_url, dest_dir)
    except RepoCloneError as exc:
        print(f"[ERR] {exc}")
        raise SystemExit(1)
    print(f"[OK]  Repository ready at: {local_path}\n")

    # ---- Stage 1: Discover ----
    files = discover_source_files(local_path, languages=args.languages)
    print(f"[OK]  Discovered {len(files)} source files.\n")

    # ---- Stage 2: Parse ----
    print("[..]  Parsing files ...")
    parsed_files: list[dict] = [parse_file(f) for f in files]
    ok_count = sum(1 for p in parsed_files if p["parse_success"])
    print(f"[OK]  Parsed {ok_count}/{len(parsed_files)} files successfully.\n")

    # ---- Stage 3: Extract & validate ----
    print("[..]  Extracting chunks ...")
    from chunk_extractor import CodeChunk
    chunks: list[CodeChunk] = extract_chunks_for_repo(parsed_files)
    report = validate_chunks(chunks)
    print(f"[OK]  Extracted {report['total_chunks']} chunks "
          f"(0 empty, {report['duplicate_chunk_ids']} duplicate IDs).\n")

    if not chunks:
        print("[!]  No chunks to embed. Exiting.")
        raise SystemExit(0)

    # ---- Stage 4: Embed ----
    print("[..]  Loading embedding model ...")
    load_embedding_model()
    model_name = get_loaded_model_name()
    print(f"[OK]  Model: {model_name}\n")

    print(f"[..]  Embedding {len(chunks)} chunks (batch_size={args.batch_size}) ...")
    embedded = embed_chunks(chunks, batch_size=args.batch_size)
    print(f"[OK]  Embedded {len(embedded)} chunks.\n")

    # Verify dimensionality consistency.
    dims = {len(e["embedding"]) for e in embedded}
    if len(dims) == 1:
        dim = dims.pop()
        print(f"[OK]  Embedding dimensionality: {dim} (consistent).\n")
    else:
        print(f"[!!] Inconsistent embedding dimensions: {dims}\n")

    # ---- Stage 4: Store ----
    collection_name = repo_name.replace("-", "_").replace(".", "_").lower()
    print(f"[..]  Storing in ChromaDB collection '{collection_name}' "
          f"at {args.chroma_dir} ...")
    store_in_chromadb(embedded, collection_name, persist_directory=args.chroma_dir)

    # Verify stored count.
    from db_client import get_chroma_client
    client = get_chroma_client(args.chroma_dir)
    collection = client.get_collection(collection_name)
    stored_count = collection.count()
    print(f"[OK]  ChromaDB collection '{collection_name}' now contains "
          f"{stored_count} items.\n")

    # ---- Summary ----
    print("-- Stage 4 Summary -------------------------------------")
    print(f"  Embedding model    : {model_name}")
    print(f"  Chunks embedded    : {len(embedded)}")
    print(f"  Vector dimension   : {dim}")
    print(f"  ChromaDB location  : {args.chroma_dir}")
    print(f"  Collection name    : {collection_name}")
    print(f"  Items in collection: {stored_count}")
    print("--------------------------------------------------------")


if __name__ == "__main__":
    main()
