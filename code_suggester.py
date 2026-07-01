"""
code_suggester.py -- Stage 7 of the Code-Aware RAG system.

Responsible for:
  1. Building a retrieval query from partial code and/or a description.
  2. Retrieving similar existing code from the indexed repository.
  3. Constructing a prompt that instructs the LLM to study the codebase's
     patterns (naming, docstrings, error handling, style) and generate a
     suggestion consistent with those conventions.

This module reuses retrieve_relevant_chunks from qa_engine.py and does NOT
duplicate retrieval logic.
"""

from __future__ import annotations

import argparse
import logging

import textwrap
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. build_suggestion_query
# ---------------------------------------------------------------------------

def build_suggestion_query(
    partial_code: str,
    description: str | None = None,
) -> str:
    """Construct the text used for retrieval from partial code and/or a description.

    If *description* is provided, it is prioritized alongside a compact
    summary of *partial_code* (first 200 chars).  If only *partial_code*
    is given, it is used directly as the retrieval query.

    Parameters:
        partial_code: A code snippet to complete or extend.
        description:  Optional natural-language description of what the
                      code should do.

    Returns:
        A string to be embedded and used for similarity search.
    """
    if description:
        # Prioritize the NL description; append a compact code preview
        # so the embedding captures both intent and code structure.
        code_preview = partial_code.strip()[:200]
        if len(partial_code.strip()) > 200:
            code_preview += " ..."
        return f"{description}\n\n{code_preview}"
    else:
        return partial_code.strip()


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_SUGGESTION_SYSTEM = textwrap.dedent("""\
    You are a code suggestion assistant. You study existing code from a
    specific codebase and generate new code that is CONSISTENT with the
    codebase's established patterns and conventions.

    RULES:
    1. Study the retrieved code chunks carefully. Pay attention to:
       - Naming conventions (snake_case vs camelCase, prefixes, etc.)
       - Function/method signature style (type hints, default values)
       - Docstring format and verbosity
       - Error handling patterns (exceptions, return codes, logging)
       - Import style and module organization
       - Commenting style and density
    2. Generate a code suggestion that follows these OBSERVED patterns.
       Do NOT invent conventions not seen in the provided chunks.
    3. Before the code, write a short "Pattern notes" section (2-4 lines)
       listing which specific functions/classes you drew patterns from
       and what conventions you observed. Use the format:
       [file_path:function_name].
    4. If the retrieved chunks are weakly related and do not show clear
       patterns relevant to the request, say so honestly in the pattern
       notes rather than confidently asserting a pattern.
    5. Output ONLY:
       a) The pattern notes (prefixed with "PATTERN NOTES:")
       b) The code suggestion (in a fenced code block)
       Do NOT output general explanations of how to code.
    6. The suggestion must be in the specified target language.
""")


def _build_suggestion_prompt(
    partial_code: str,
    description: str | None,
    language: str,
    retrieved_chunks: list[dict],
    max_context_chars: int = 32000,
) -> str:
    """Build the full LLM prompt for code suggestion.

    Parameters:
        partial_code:     The code to complete or extend.
        description:      Optional NL description.
        language:         Target programming language.
        retrieved_chunks: Similar existing chunks from the codebase.

    Returns:
        A fully-formatted prompt string.
    """
    parts: list[str] = [_SUGGESTION_SYSTEM]
    parts.append("=" * 60)
    parts.append("EXISTING CODEBASE PATTERNS (study these)")
    parts.append("=" * 60)

    current_len = sum(len(p) for p in parts)

    for i, chunk in enumerate(retrieved_chunks, 1):
        parent = chunk.get("parent_class", "none")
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
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(
                "Context window limit reached (%d chars). Truncating remaining %d chunks.",
                max_context_chars,
                len(retrieved_chunks) - i + 1
            )
            parts.append(f"--- (Note: {len(retrieved_chunks) - i + 1} additional retrieved chunks were omitted for length) ---\n")
            break

        parts.append(header)
        parts.append(chunk["source_code"])
        parts.append("")
        current_len += len(chunk_text)

    parts.append("=" * 60)
    parts.append("SUGGESTION REQUEST")
    parts.append("=" * 60)
    parts.append(f"Target language: {language}")

    if description:
        parts.append(f"\nDescription: {description}")

    if partial_code.strip():
        parts.append(f"\nPartial code to complete/extend:\n```{language}")
        parts.append(partial_code.strip())
        parts.append("```")

    if not partial_code.strip() and description:
        parts.append(
            "\nNo partial code provided. Generate a complete implementation "
            "based on the description, following the patterns observed above."
        )

    return "\n".join(parts)




# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _parse_response(raw: str) -> tuple[str, str]:
    """Parse the LLM response into pattern notes and suggestion code.

    Parameters:
        raw: The raw LLM response text.

    Returns:
        A tuple of (pattern_notes, suggestion_code).
    """
    pattern_notes = ""
    suggestion_code = ""

    lines = raw.strip().splitlines()

    # Extract PATTERN NOTES section
    in_notes = False
    in_code = False
    code_lines: list[str] = []
    notes_lines: list[str] = []

    for line in lines:
        upper = line.strip().upper()
        if upper.startswith("PATTERN NOTES"):
            in_notes = True
            in_code = False
            # Include text after the colon on the same line
            after = line.split(":", 1)
            if len(after) > 1 and after[1].strip():
                notes_lines.append(after[1].strip())
            continue

        if line.strip().startswith("```"):
            if in_code:
                # End of code block
                in_code = False
                continue
            else:
                # Start of code block
                in_code = True
                in_notes = False
                continue

        if in_code:
            code_lines.append(line)
        elif in_notes:
            if line.strip():
                notes_lines.append(line.strip())

    pattern_notes = "\n".join(notes_lines) if notes_lines else "(no pattern notes)"
    suggestion_code = "\n".join(code_lines) if code_lines else raw

    return pattern_notes, suggestion_code


# ---------------------------------------------------------------------------
# 2. generate_suggestion
# ---------------------------------------------------------------------------

def generate_suggestion(
    partial_code: str,
    description: str | None,
    collection_name: str,
    language: str,
    top_k: int = 4,
    llm_provider: str = "groq",
    persist_directory: str = "./chroma_db",
) -> dict:
    """Generate a code suggestion grounded in the codebase's patterns.

    Parameters:
        partial_code:      Code snippet to complete/extend (can be empty
                           if *description* is provided).
        description:       Optional NL description of what the code should do.
        collection_name:   ChromaDB collection to query.
        language:          Target programming language (e.g. ``"python"``).
        top_k:             Number of chunks to retrieve (default 4).
        llm_provider:      ``"groq"`` or ``"anthropic"`` (default ``"groq"``).
        persist_directory: Path to the ChromaDB database.

    Returns:
        A dictionary with:

        - ``suggestion_code``  (*str*)        -- the generated code.
        - ``pattern_notes``    (*str*)        -- which patterns were observed.
        - ``based_on_chunks``  (*list[dict]*) -- metadata for each chunk
          retrieved (``name``, ``relative_path``, ``start_line``,
          ``end_line``).

    Raises:
        MissingAPIKeyError: If the API key for the selected provider is
            not set.
        ValueError: If *llm_provider* is unsupported, or if both
            *partial_code* and *description* are empty.
    """
    from qa_engine import retrieve_relevant_chunks, MissingAPIKeyError

    if llm_provider not in ("groq", "anthropic"):
        raise ValueError(
            f"Unsupported llm_provider '{llm_provider}'. "
            "Choose 'groq' or 'anthropic'."
        )

    if not partial_code.strip() and not description:
        raise ValueError(
            "At least one of partial_code or description must be provided."
        )

    # 1. Build query and retrieve similar chunks
    query_text = build_suggestion_query(partial_code, description)
    logger.info("Suggestion query: %s", query_text[:100])

    retrieved = retrieve_relevant_chunks(
        query_text, collection_name,
        persist_directory=persist_directory,
        top_k=top_k,
    )

    if not retrieved:
        return {
            "suggestion_code": "# No similar code found in the indexed repository.",
            "pattern_notes": "No chunks were retrieved. Ensure the repository "
                             "has been indexed (Stages 1-4) before requesting suggestions.",
            "based_on_chunks": [],
        }

    # 2. Build prompt
    prompt = _build_suggestion_prompt(
        partial_code, description, language, retrieved
    )
    logger.info("Prompt length: %d chars, %d chunks.", len(prompt), len(retrieved))

    # 3. Call LLM
    logger.info("Calling LLM provider: %s", llm_provider)
    from llm_client import call_llm
    raw_response = call_llm(
        llm_provider,
        _SUGGESTION_SYSTEM,
        [{"role": "user", "content": prompt}],
        max_tokens=2048,
        temperature=0.3,
    )

    # 4. Parse response
    pattern_notes, suggestion_code = _parse_response(raw_response)

    # 5. Build based_on list from actual retrieved metadata (never fabricated)
    based_on = [
        {
            "name": c["name"],
            "relative_path": c["relative_path"],
            "start_line": c["start_line"],
            "end_line": c["end_line"],
        }
        for c in retrieved
    ]

    return {
        "suggestion_code": suggestion_code,
        "pattern_notes": pattern_notes,
        "based_on_chunks": based_on,
    }


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI: generate a code suggestion from an indexed codebase."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Stage 7 -- Generate code suggestions grounded in codebase patterns.",
    )
    parser.add_argument(
        "collection_name",
        help="ChromaDB collection name (e.g. 'flask').",
    )
    parser.add_argument(
        "language",
        help="Target language (e.g. 'python', 'javascript').",
    )
    parser.add_argument(
        "--code",
        default="",
        help="Partial code snippet to complete/extend.",
    )
    parser.add_argument(
        "--description",
        default=None,
        help="Natural-language description of what the code should do.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of similar chunks to retrieve (default: 4).",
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

    if not args.code.strip() and not args.description:
        print("[ERR] Provide at least --code or --description.")
        raise SystemExit(1)

    # Show what we're working with
    from embed_and_store import load_embedding_model, get_loaded_model_name
    load_embedding_model()
    model_name = get_loaded_model_name()
    print(f"[OK]  Embedding model: {model_name}")
    print(f"[OK]  LLM provider: {args.provider}")
    print(f"[OK]  Collection: {args.collection_name}")
    print(f"[OK]  Language: {args.language}\n")

    if args.description:
        print(f"[..]  Description: {args.description}")
    if args.code.strip():
        preview = args.code.strip()[:80]
        print(f"[..]  Code: {preview}{'...' if len(args.code.strip()) > 80 else ''}")
    print()

    from qa_engine import MissingAPIKeyError
    try:
        result = generate_suggestion(
            partial_code=args.code,
            description=args.description,
            collection_name=args.collection_name,
            language=args.language,
            top_k=args.top_k,
            llm_provider=args.provider,
            persist_directory=args.chroma_dir,
        )
    except MissingAPIKeyError as exc:
        print(f"[ERR] {exc}")
        raise SystemExit(1)
    except ValueError as exc:
        print(f"[ERR] {exc}")
        raise SystemExit(1)

    # ---- Display suggestion ----
    print("=" * 60)
    print("PATTERN NOTES")
    print("=" * 60)
    print(result["pattern_notes"])
    print()

    print("=" * 60)
    print("SUGGESTED CODE")
    print("=" * 60)
    print(result["suggestion_code"])
    print()

    # ---- Display sources ----
    print("-- Based on chunks -------------------------------------")
    if result["based_on_chunks"]:
        for i, src in enumerate(result["based_on_chunks"], 1):
            print(
                f"  {i}. {src['name']} "
                f"({src['relative_path']}, "
                f"lines {src['start_line']}-{src['end_line']})"
            )
    else:
        print("  (no chunks retrieved)")
    print("--------------------------------------------------------")


if __name__ == "__main__":
    main()
