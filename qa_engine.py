"""
qa_engine.py -- Stage 5 of the Code-Aware RAG system.

Responsible for:
  1. Embedding user questions with the SAME model used for code chunks.
  2. Retrieving the most relevant code chunks from ChromaDB.
  3. Constructing a grounded prompt with retrieval context.
  4. Calling an LLM (Groq or Anthropic) to generate a cited answer.

This is the final query-time module of the pipeline.
"""

from __future__ import annotations

import argparse
import logging

import pathlib
import textwrap
from typing import Any

import chromadb

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Re-export MissingAPIKeyError for backward compatibility
# ---------------------------------------------------------------------------
# Canonical definition is now in llm_client.py.  Modules that previously
# imported ``from qa_engine import MissingAPIKeyError`` continue to work.

from llm_client import MissingAPIKeyError  # noqa: F401


# ---------------------------------------------------------------------------
# 1. embed_query
# ---------------------------------------------------------------------------

def embed_query(question: str) -> list[float]:
    """Embed a user question using the same model as Stage 4.

    Imports and reuses ``load_embedding_model`` / ``get_loaded_model_name``
    from ``embed_and_store`` to guarantee the query embedding comes from
    the exact same model used for document embeddings.

    Parameters:
        question: A natural-language question about the codebase.

    Returns:
        The embedding vector as a list of floats.
    """
    from embed_and_store import load_embedding_model, get_loaded_model_name

    model = load_embedding_model()
    model_name = get_loaded_model_name()
    logger.info("Embedding query with model: %s", model_name)

    # encode() returns a numpy array; convert to list for ChromaDB.
    vector = model.encode(question, convert_to_numpy=True)
    return vector.tolist()


# ---------------------------------------------------------------------------
# 2. retrieve_relevant_chunks
# ---------------------------------------------------------------------------

def retrieve_relevant_chunks(
    question: str,
    collection_name: str,
    persist_directory: str = "./chroma_db",
    top_k: int = 5,
    language: str | None = None,
    chunk_type: str | None = None,
) -> list[dict]:
    """Retrieve the top-k most similar chunks for a question.

    Parameters:
        question:          Natural-language question.
        collection_name:   ChromaDB collection to query.
        persist_directory: Path to the on-disk ChromaDB database.
        top_k:             Maximum number of chunks to retrieve.
        language:          Optional filter for programming language.
        chunk_type:        Optional filter for chunk type (e.g. 'function').

    Returns:
        A list of dictionaries, each containing:
        ``source_code``, ``relative_path``, ``name``, ``chunk_type``,
        ``parent_class``, ``start_line``, ``end_line``, ``language``,
        and ``distance`` (cosine distance from ChromaDB).
        If fewer than *top_k* items exist, all are returned.
    """
    query_embedding = embed_query(question)
    from db_client import get_chroma_client
    client = get_chroma_client(persist_directory)
    collection = client.get_collection(collection_name)

    # Clamp top_k to the collection size to avoid ChromaDB errors.
    item_count = collection.count()
    effective_k = min(top_k, item_count)

    if effective_k == 0:
        logger.warning("Collection '%s' is empty.", collection_name)
        return []

    # Build ChromaDB metadata filter
    where = {}
    if language:
        where["language"] = language
    if chunk_type:
        where["chunk_type"] = chunk_type
    
    where_clause = None
    if len(where) > 1:
        where_clause = {"$and": [{k: v} for k, v in where.items()]}
    elif len(where) == 1:
        where_clause = where

    # Vector Search
    vector_fetch_count = min(50, item_count)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=vector_fetch_count,
        where=where_clause,
        include=["distances"],
    )
    vector_ids = results["ids"][0] if results["ids"] else []

    # BM25 Search
    from bm25_utils import get_bm25_scores
    bm25_scores = get_bm25_scores(question, collection_name, persist_directory, language, chunk_type)
    
    if bm25_scores:
        bm25_ranked = sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
        bm25_top_ids = [k for k, v in bm25_ranked[:50]]
    else:
        # Fallback to vector-only if BM25 index is missing
        bm25_top_ids = []

    # Reciprocal Rank Fusion (RRF)
    RRF_K = 60
    rrf_scores = {}
    
    for rank, chunk_id in enumerate(vector_ids):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
        
    for rank, chunk_id in enumerate(bm25_top_ids):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
        
    final_ranked_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    top_ids = [k for k, v in final_ranked_ids[:effective_k]]
    
    if not top_ids:
        return []

    # Fetch full documents for the final top-k IDs
    fetch_results = collection.get(
        ids=top_ids,
        include=["documents", "metadatas"],
    )

    # Re-order fetched results to match the RRF ranking order
    id_to_data = {}
    for c_id, doc, meta in zip(fetch_results["ids"], fetch_results["documents"], fetch_results["metadatas"]):
        id_to_data[c_id] = {"doc": doc, "meta": meta}

    chunks: list[dict] = []
    for c_id in top_ids:
        if c_id not in id_to_data:
            continue
        doc = id_to_data[c_id]["doc"]
        meta = id_to_data[c_id]["meta"]
        chunks.append({
            "source_code": doc,
            "relative_path": meta.get("relative_path", ""),
            "name": meta.get("name", ""),
            "chunk_type": meta.get("chunk_type", ""),
            "parent_class": meta.get("parent_class", "none"),
            "start_line": meta.get("start_line", 0),
            "end_line": meta.get("end_line", 0),
            "language": meta.get("language", ""),
            "distance": rrf_scores.get(c_id, 0.0), # Storing RRF score here
        })

    return chunks


# ---------------------------------------------------------------------------
# 3. build_qa_prompt
# ---------------------------------------------------------------------------

_SYSTEM_INSTRUCTIONS = textwrap.dedent("""\
    You are an expert code analysis chatbot. You have deep understanding of
    the repository the user is asking about.  You are given:
      (a) the full file tree of the repository,
      (b) the most relevant code snippets retrieved from the codebase, and
      (c) the conversation history so far.

    RULES:
    1. Answer based on the provided code context and file tree.
       Use the file tree to answer structural questions ("where are tests?",
       "what modules exist?", "how is the project organised?").
    2. For claims about specific code, cite the file path and
       function/class name.  Use the format: [file_path:function_name].
    3. If the provided context is insufficient for a detailed answer,
       say so explicitly, but still provide what you can infer from the
       file tree and the chunks you do have.
    4. Do not fabricate code that is not shown.
    5. Be conversational, thorough, and helpful. You may reference
       earlier parts of the conversation naturally.
    6. When explaining code, include relevant details about how
       functions interact, what design patterns are used, and how data
       flows through the system.
""")


def _build_file_tree(collection_name: str,
                     repo_base: str = "./cloned_repos") -> str | None:
    """Generate a text file tree for the cloned repository.

    Walks the local clone directory and produces a compact tree listing
    that gives the LLM a global view of the project structure.
    Returns ``None`` if the directory does not exist.
    """
    repo_dir = pathlib.Path(repo_base)
    # The directory name might differ from the collection name because
    # derive_collection_name lowercases / sanitises.  Try common variants.
    candidates = list(repo_dir.glob("*"))
    target = None
    for cand in candidates:
        if cand.is_dir() and cand.name.lower().replace("-", "").replace("_", "") == \
                collection_name.lower().replace("-", "").replace("_", ""):
            target = cand
            break
    if target is None:
        return None

    lines: list[str] = []
    skip_dirs = {".git", "__pycache__", "node_modules", ".tox", ".mypy_cache",
                 ".pytest_cache", "venv", ".venv", ".eggs", "dist", "build"}

    for path in sorted(target.rglob("*")):
        # Skip hidden / generated directories
        parts = path.relative_to(target).parts
        if any(p in skip_dirs or p.startswith(".") for p in parts):
            continue
        depth = len(parts) - 1
        prefix = "  " * depth + ("[dir]  " if path.is_dir() else "- ")
        lines.append(prefix + path.name)

    if not lines:
        return None
    return "\n".join(lines[:500])  # cap to avoid blowing up the context


def build_qa_prompt(question: str,
                    retrieved_chunks: list[dict],
                    file_tree: str | None = None,
                    max_context_chars: int = 32000) -> str:
    """Construct a grounded LLM prompt from the question and retrieved code.

    Parameters:
        question:          The user's natural-language question.
        retrieved_chunks:  Chunks from :func:`retrieve_relevant_chunks`.
        file_tree:         Optional repository file tree string.

    Returns:
        A fully-formatted prompt string ready to send to an LLM.
    """
    parts: list[str] = []

    # File tree section (global context)
    if file_tree:
        parts.append("=" * 60)
        parts.append("REPOSITORY FILE TREE")
        parts.append("=" * 60)
        parts.append(file_tree)
        parts.append("")

    parts.append("=" * 60)
    parts.append("CODE CONTEXT")
    parts.append("=" * 60)

    # Keep track of characters to avoid blowing up the context window.
    # 32000 chars is roughly 8000 tokens.
    current_len = sum(len(p) for p in parts)
    
    for i, chunk in enumerate(retrieved_chunks, 1):
        parent = chunk["parent_class"]
        parent_str = f" (in class {parent})" if parent and parent != "none" else ""
        header = (
            f"--- Chunk {i}: {chunk['chunk_type']} '{chunk['name']}'"
            f"{parent_str} ---\n"
            f"File: {chunk['relative_path']}  |  "
            f"Lines: {chunk['start_line']}-{chunk['end_line']}  |  "
            f"Language: {chunk['language']}"
        )
        chunk_text = header + "\n" + chunk["source_code"] + "\n\n"
        
        if current_len + len(chunk_text) > max_context_chars:
            logger.warning(
                "Context window limit reached (%d chars). Truncating remaining %d chunks.",
                max_context_chars,
                len(retrieved_chunks) - i + 1
            )
            parts.append(f"--- (Note: {len(retrieved_chunks) - i + 1} additional retrieved chunks were omitted for length) ---\n")
            break

        parts.append(header)
        parts.append(chunk["source_code"])
        parts.append("")  # blank line between chunks
        current_len += len(chunk_text)

    parts.append("=" * 60)
    parts.append("QUESTION")
    parts.append("=" * 60)
    parts.append(question)

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4. generate_answer
# ---------------------------------------------------------------------------


def generate_answer(
    question: str,
    collection_name: str,
    top_k: int = 15,
    llm_provider: str = "groq",
    persist_directory: str = "./chroma_db",
    chat_history: list[dict] | None = None,
    language: str | None = None,
    chunk_type: str | None = None,
) -> dict[str, Any]:
    """Run the full RAG pipeline: retrieve chunks, build prompt, call LLM.

    Parameters:
        question:          Natural-language question about the codebase.
        collection_name:   ChromaDB collection to query.
        top_k:             Number of chunks to retrieve (default 15).
        llm_provider:      ``"groq"`` or ``"anthropic"`` (default ``"groq"``).
        persist_directory: Path to the ChromaDB database.
        chat_history:      Optional list of previous messages, each a dict
                           with ``role`` (``"user"`` / ``"assistant"``) and
                           ``content`` keys.
        language:          Optional filter for programming language.
        chunk_type:        Optional filter for chunk type (e.g. 'function').

    Returns:
        A dictionary with:

        - ``question``          (*str*)        -- the original question.
        - ``answer``            (*str*)        -- the LLM's response.
        - ``sources``           (*list[dict]*) -- metadata for each chunk
          actually retrieved (``relative_path``, ``name``, ``start_line``,
          ``end_line``).
        - ``llm_provider_used`` (*str*)        -- which provider was called.

    Raises:
        MissingAPIKeyError: If the API key env var for the selected
            provider is not set.
        ValueError: If *llm_provider* is not ``"groq"`` or ``"anthropic"``.
    """
    if llm_provider not in ("groq", "anthropic"):
        raise ValueError(
            f"Unsupported llm_provider '{llm_provider}'. "
            "Choose 'groq' or 'anthropic'."
        )

    # 1. Retrieve
    # 2. Retrieve top-k chunks using Hybrid Search and Metadata Filtering
    logger.info("Retrieving top-%d chunks for: %s", top_k, question)
    retrieved = retrieve_relevant_chunks(
        question=question,
        collection_name=collection_name,
        persist_directory=persist_directory,
        top_k=top_k,
        language=language,
        chunk_type=chunk_type,
    )

    if not retrieved:
        return {
            "question": question,
            "answer": "No code chunks were found in the collection. "
                      "Please ensure the repository has been indexed "
                      "(Stages 1-4) before querying.",
            "sources": [],
            "llm_provider_used": llm_provider,
        }

    # 2. Build file tree for global context
    file_tree = _build_file_tree(collection_name)
    if file_tree:
        logger.info("Injected file tree (%d lines) into prompt.",
                     file_tree.count("\n") + 1)

    # 3. Build prompt (the current question + code context)
    prompt = build_qa_prompt(question, retrieved, file_tree=file_tree)
    logger.info("Prompt length: %d chars, %d chunks.", len(prompt), len(retrieved))

    # 4. Construct multi-turn messages array
    messages: list[dict] = []
    if chat_history:
        # Include prior conversation turns so the LLM has memory
        # Truncate history by dropping oldest turns if too long (Phase 2b proper)
        MAX_HISTORY_CHARS = 8000
        history_len = sum(len(msg.get("content", "")) for msg in chat_history)
        
        while chat_history and history_len > MAX_HISTORY_CHARS:
            dropped = chat_history.pop(0)
            history_len -= len(dropped.get("content", ""))
            logger.info("Dropped oldest history turn to manage context window.")
            
        for msg in chat_history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
    # The current turn: code context + question combined into one user message
    messages.append({"role": "user", "content": prompt})

    # 5. Call LLM
    logger.info("Calling LLM provider: %s (messages: %d)",
                llm_provider, len(messages))
    from llm_client import call_llm
    answer_text = call_llm(llm_provider, _SYSTEM_INSTRUCTIONS, messages)

    # 6. Build sources list from actual retrieved metadata (never fabricated).
    sources = [
        {
            "relative_path": c["relative_path"],
            "name": c["name"],
            "start_line": c["start_line"],
            "end_line": c["end_line"],
        }
        for c in retrieved
    ]

    return {
        "question": question,
        "answer": answer_text,
        "sources": sources,
        "llm_provider_used": llm_provider,
    }


def generate_answer_stream(
    question: str,
    collection_name: str,
    top_k: int = 15,
    llm_provider: str = "groq",
    persist_directory: str = "./chroma_db",
    chat_history: list[dict] | None = None,
    language: str | None = None,
    chunk_type: str | None = None,
):
    """Run the RAG pipeline and yield the answer as a stream of dicts."""
    logger.info("Retrieving top-%d chunks for streaming: %s", top_k, question)
    retrieved = retrieve_relevant_chunks(
        question=question,
        collection_name=collection_name,
        persist_directory=persist_directory,
        top_k=top_k,
        language=language,
        chunk_type=chunk_type,
    )

    sources = []
    if retrieved:
        sources = [
            {
                "name": c["name"],
                "relative_path": c["relative_path"],
                "start_line": c["start_line"],
                "end_line": c["end_line"],
            }
            for c in retrieved
        ]
        
    yield {"type": "sources", "sources": sources}

    if not retrieved:
        logger.warning("No chunks found. LLM will answer without context.")
        file_tree = None
    else:
        file_tree = _build_file_tree(collection_name)

    prompt = build_qa_prompt(question, retrieved, file_tree)
    
    messages = []
    if chat_history:
        MAX_HISTORY_CHARS = 8000
        history_len = sum(len(msg.get("content", "")) for msg in chat_history)
        
        while chat_history and history_len > MAX_HISTORY_CHARS:
            dropped = chat_history.pop(0)
            history_len -= len(dropped.get("content", ""))
            logger.info("Dropped oldest history turn to manage context window.")
            
        for msg in chat_history:
            if msg.get("role") in ("user", "assistant"):
                messages.append(msg)
                
    messages.append({"role": "user", "content": prompt})

    from llm_client import call_llm_stream
    logger.info("Calling LLM provider '%s' (streaming)...", llm_provider)
    
    for chunk in call_llm_stream(
        provider=llm_provider,
        system_prompt=_SYSTEM_INSTRUCTIONS,
        messages=messages,
    ):
        yield {"type": "chunk", "content": chunk}


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI: ask a question about an indexed codebase."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Stage 5 -- Ask questions about an indexed codebase.",
    )
    parser.add_argument(
        "collection_name",
        help="ChromaDB collection name (typically the repo name, e.g. 'markupsafe').",
    )
    parser.add_argument(
        "question",
        help="Natural-language question about the codebase.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5).",
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "anthropic"],
        default="groq",
        help="LLM provider (default: groq).",
    )
    parser.add_argument(
        "--chroma-dir",
        default="./chroma_db",
        help="ChromaDB persist directory (default: ./chroma_db).",
    )
    args = parser.parse_args()

    # Verify embedding model identity.
    from embed_and_store import load_embedding_model, get_loaded_model_name
    load_embedding_model()
    model_name = get_loaded_model_name()
    print(f"[OK]  Embedding model: {model_name}")
    print(f"[OK]  LLM provider: {args.provider}\n")

    print(f"[..]  Question: {args.question}\n")

    try:
        result = generate_answer(
            question=args.question,
            collection_name=args.collection_name,
            top_k=args.top_k,
            llm_provider=args.provider,
            persist_directory=args.chroma_dir,
        )
    except MissingAPIKeyError as exc:
        print(f"[ERR] {exc}")
        raise SystemExit(1)

    # ---- Display answer ----
    print("=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(result["answer"])
    print()

    # ---- Display sources ----
    print("-- Sources ---------------------------------------------")
    if result["sources"]:
        for i, src in enumerate(result["sources"], 1):
            print(
                f"  {i}. {src['name']} "
                f"({src['relative_path']}, "
                f"lines {src['start_line']}-{src['end_line']})"
            )
    else:
        print("  (no sources)")
    print("--------------------------------------------------------")
    print(f"\nLLM provider: {result['llm_provider_used']}")


if __name__ == "__main__":
    main()
