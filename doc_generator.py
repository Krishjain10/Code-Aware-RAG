"""
doc_generator.py -- Stage 8 of the Code-Aware RAG system.

Responsible for:
  1. Generating function/method/class docstrings from source code chunks.
  2. Evaluating existing docstrings for accuracy and completeness.
  3. Producing file-level summaries from chunk names and docstrings.
  4. Writing a unified GENERATED_DOCS.md for the entire repository.

All documentation is generated strictly from the actual source code
provided in each chunk — the LLM is explicitly forbidden from describing
behavior not evidenced in the code.
"""

from __future__ import annotations

import argparse
import logging

import textwrap
import time
from collections import defaultdict
from typing import Any

import chromadb

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM helper — delegates to the shared llm_client module
# ---------------------------------------------------------------------------

def _call_llm(prompt: str, system: str, llm_provider: str) -> str:
    """Call the selected LLM provider with a system + user prompt.

    Thin wrapper around :func:`llm_client.call_llm` with doc-generation
    defaults (``max_tokens=1024``).

    Parameters:
        prompt:       The user prompt.
        system:       The system instructions.
        llm_provider: ``"groq"`` or ``"anthropic"``.

    Returns:
        The LLM's response text.

    Raises:
        MissingAPIKeyError: If the required API key is not set.
    """
    from llm_client import call_llm
    return call_llm(
        provider=llm_provider,
        system_prompt=system,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
        temperature=0.2,
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_DOCSTRING_SYSTEM = textwrap.dedent("""\
    You are a precise code documentation assistant. You generate or
    evaluate docstrings based STRICTLY on the source code provided.

    RULES:
    1. Base your documentation ONLY on what is visible in the provided
       source code. Do NOT invent behavior, parameters, return values,
       or exceptions that are not evidenced in the code.
    2. Generate docstrings in the idiomatic style for the given language:
       - Python: Google-style or NumPy-style docstrings
       - JavaScript/TypeScript: JSDoc-style comments
    3. Include: a summary line, parameters (with types if inferrable),
       return value (with type if inferrable), and any exceptions that
       appear to be raised.
    4. Be concise. Do not add filler text or repeat the function name
       in the summary.
    5. When evaluating an existing docstring, be fair: only flag it as
       outdated if there is a genuine inaccuracy or missing information
       relative to the actual code. Minor style differences are not
       grounds for flagging.
""")

_GENERATE_TEMPLATE = textwrap.dedent("""\
    Generate a docstring for the following {chunk_type}.

    Language: {language}
    Name: {name}
    {parent_info}

    Source code:
    ```{language}
    {source_code}
    ```

    Output ONLY the docstring text (no code fences, no function signature).
    Start directly with the summary line.
""")

_EVALUATE_TEMPLATE = textwrap.dedent("""\
    Evaluate the existing docstring for accuracy and completeness relative
    to the actual source code.

    Language: {language}
    Name: {name}
    {parent_info}

    Existing docstring:
    ```
    {existing_docstring}
    ```

    Source code:
    ```{language}
    {source_code}
    ```

    Respond in exactly this format:

    VERDICT: ACCURATE or OUTDATED
    REASON: (one line explaining why, or "No issues found.")
    IMPROVED_DOCSTRING: (if OUTDATED, provide an improved docstring below.
    If ACCURATE, write "N/A".)
""")

_FILE_SUMMARY_SYSTEM = textwrap.dedent("""\
    You are a code documentation assistant. You write concise file-level
    summaries based on the function and class names and their docstrings.

    RULES:
    1. Summarize what this file's responsibility appears to be.
    2. Write 3-6 sentences, suitable for a file header comment or README.
    3. Base your summary ONLY on the provided names and descriptions.
    4. Do NOT speculate about behavior not described.
    5. Output ONLY the summary text — no headings, no bullet points, no
       code blocks.
""")


# ---------------------------------------------------------------------------
# 1. generate_function_docstring
# ---------------------------------------------------------------------------

def generate_function_docstring(
    chunk: dict,
    llm_provider: str = "groq",
) -> dict:
    """Generate or evaluate a docstring for a single code chunk.

    If the chunk has no existing docstring, generates one from scratch
    based on the source code.  If it has an existing docstring, evaluates
    whether it is accurate and either confirms it or generates an improved
    version.

    Parameters:
        chunk:        A dictionary with keys: ``source_code``, ``name``,
                      ``chunk_type``, ``language``, ``parent_class`` (or
                      ``"none"``), ``docstring_or_comment`` (or ``"none"``).
        llm_provider: ``"groq"`` or ``"anthropic"``.

    Returns:
        A dictionary with:

        - ``chunk_name``            (*str*)  -- the chunk's name.
        - ``generated_docstring``   (*str*)  -- the docstring text.
        - ``had_existing_docstring`` (*bool*) -- whether one already existed.
        - ``flagged_as_outdated``   (*bool*) -- True only if an existing
          docstring was found to be inaccurate.
    """
    name = chunk.get("name", "unknown")
    chunk_type = chunk.get("chunk_type", "function")
    language = chunk.get("language", "python")
    source_code = chunk.get("source_code", "")
    parent_class = chunk.get("parent_class", "none")
    existing = chunk.get("docstring_or_comment", "none")

    parent_info = (
        f"Parent class: {parent_class}"
        if parent_class and parent_class != "none"
        else "Top-level (no parent class)"
    )

    has_existing = bool(existing and existing.strip() and existing != "none")

    if not has_existing:
        # ---- Generate from scratch ----
        prompt = _GENERATE_TEMPLATE.format(
            chunk_type=chunk_type,
            language=language,
            name=name,
            parent_info=parent_info,
            source_code=source_code,
        )
        raw = _call_llm(prompt, _DOCSTRING_SYSTEM, llm_provider)
        return {
            "chunk_name": name,
            "generated_docstring": raw.strip(),
            "had_existing_docstring": False,
            "flagged_as_outdated": False,
        }

    else:
        # ---- Evaluate existing ----
        prompt = _EVALUATE_TEMPLATE.format(
            chunk_type=chunk_type,
            language=language,
            name=name,
            parent_info=parent_info,
            existing_docstring=existing,
            source_code=source_code,
        )
        raw = _call_llm(prompt, _DOCSTRING_SYSTEM, llm_provider)
        return _parse_evaluation(raw, name, existing)


def _parse_evaluation(raw: str, name: str, original: str) -> dict:
    """Parse the LLM's evaluation response into a structured result.

    Parameters:
        raw:      The raw LLM response.
        name:     The chunk name.
        original: The original existing docstring.

    Returns:
        A result dictionary (same shape as generate_function_docstring).
    """
    lines = raw.strip().splitlines()
    verdict = "ACCURATE"
    reason = ""
    improved_lines: list[str] = []
    in_improved = False

    for line in lines:
        upper = line.strip().upper()
        if upper.startswith("VERDICT:"):
            v = line.split(":", 1)[1].strip().upper()
            verdict = "OUTDATED" if "OUTDATED" in v else "ACCURATE"
        elif upper.startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
        elif upper.startswith("IMPROVED_DOCSTRING:"):
            after = line.split(":", 1)[1].strip()
            if after and after.upper() != "N/A":
                improved_lines.append(after)
            in_improved = True
        elif in_improved:
            improved_lines.append(line)

    flagged = verdict == "OUTDATED"

    if flagged and improved_lines:
        docstring = "\n".join(improved_lines).strip()
        # Strip code fences if the LLM wrapped it
        if docstring.startswith("```"):
            docstring = "\n".join(
                l for l in docstring.splitlines()
                if not l.strip().startswith("```")
            ).strip()
    elif flagged:
        # Flagged but no improved docstring provided — use reason
        docstring = f"[OUTDATED] {reason}\n\nOriginal: {original}"
    else:
        docstring = f"[CONFIRMED ACCURATE, no change needed]\n\n{original}"

    return {
        "chunk_name": name,
        "generated_docstring": docstring,
        "had_existing_docstring": True,
        "flagged_as_outdated": flagged,
    }


# ---------------------------------------------------------------------------
# 2. generate_file_summary
# ---------------------------------------------------------------------------

def generate_file_summary(
    chunks: list[dict],
    relative_path: str,
    llm_provider: str = "groq",
) -> str:
    """Generate a 3-6 sentence summary of a source file.

    This function accepts **pre-filtered** chunks: the caller must pass
    only the chunks belonging to the file at *relative_path*.  This is
    documented here and enforced in ``generate_repo_documentation``.

    For efficiency, the prompt uses only chunk names, types, and
    docstrings — not the full source code of every chunk.

    Parameters:
        chunks:        Pre-filtered list of chunk dicts for this file.
        relative_path: The file's relative path in the repository.
        llm_provider:  ``"groq"`` or ``"anthropic"``.

    Returns:
        A plain-text summary, 3-6 sentences.
    """
    if not chunks:
        return f"No functions, classes, or methods were extracted from {relative_path}."

    # Build a compact summary of what's in this file
    descriptions: list[str] = []
    for c in chunks:
        ctype = c.get("chunk_type", "?")
        cname = c.get("name", "?")
        parent = c.get("parent_class", "none")
        doc = c.get("docstring_or_comment", "none")
        if doc == "none" or not doc:
            doc = "(no docstring)"

        # Truncate long docstrings for prompt efficiency
        if len(doc) > 200:
            doc = doc[:200] + "..."

        entry = f"- {ctype} '{cname}'"
        if parent and parent != "none":
            entry += f" (in class {parent})"
        entry += f": {doc}"
        descriptions.append(entry)

    prompt = (
        f"File: {relative_path}\n\n"
        f"This file contains {len(chunks)} code units:\n\n"
        + "\n".join(descriptions)
        + "\n\nWrite a 3-6 sentence summary of this file's purpose."
    )

    return _call_llm(prompt, _FILE_SUMMARY_SYSTEM, llm_provider).strip()


# ---------------------------------------------------------------------------
# 3. generate_repo_documentation
# ---------------------------------------------------------------------------

def generate_repo_documentation(
    chunks: list[dict],
    output_path: str = "./GENERATED_DOCS.md",
    llm_provider: str = "groq",
    progress_interval: int = 10,
) -> dict:
    """Generate full repository documentation to a Markdown file.

    Groups chunks by ``relative_path``, generates a file summary for each
    file, and a docstring for each function/class/method chunk.

    Parameters:
        chunks:            List of chunk dicts (from ChromaDB or Stage 3).
        output_path:       Where to write the Markdown file.
        llm_provider:      ``"groq"`` or ``"anthropic"``.
        progress_interval: Print progress every N chunks.

    Returns:
        A summary dictionary with:

        - ``total_chunks_documented`` (*int*)
        - ``total_files_summarized``  (*int*)
        - ``had_existing_docstring``  (*int*)
        - ``confirmed_accurate``      (*int*)
        - ``flagged_outdated``        (*int*)
        - ``newly_generated``         (*int*)
    """
    t_start = time.perf_counter()

    # Group chunks by file
    by_file: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_file[c.get("relative_path", "unknown")].append(c)

    # Sort files for deterministic output
    sorted_files = sorted(by_file.keys())

    total = len(chunks)
    documented = 0
    files_summarized = 0
    had_existing = 0
    confirmed = 0
    flagged = 0
    newly_generated = 0

    md_lines: list[str] = []
    md_lines.append("# Generated Repository Documentation\n")
    md_lines.append(f"*Auto-generated by `doc_generator.py` — "
                    f"{len(chunks)} chunks across {len(sorted_files)} files.*\n")
    md_lines.append("---\n")

    for file_path in sorted_files:
        file_chunks = by_file[file_path]

        # ---- File summary ----
        print(f"\n[..]  Summarizing {file_path} ({len(file_chunks)} chunks) ...")
        try:
            summary = generate_file_summary(file_chunks, file_path, llm_provider)
            files_summarized += 1
        except Exception as exc:
            logger.error("Failed to summarize %s: %s", file_path, exc)
            summary = f"*(summary generation failed: {exc})*"

        md_lines.append(f"## `{file_path}`\n")
        md_lines.append(f"{summary}\n")

        # ---- Per-chunk documentation ----
        # Sort chunks by start_line for logical ordering
        sorted_chunks = sorted(file_chunks, key=lambda c: c.get("start_line", 0))

        for chunk in sorted_chunks:
            documented += 1
            ctype = chunk.get("chunk_type", "?")
            cname = chunk.get("name", "?")
            sl = chunk.get("start_line", "?")
            el = chunk.get("end_line", "?")

            try:
                result = generate_function_docstring(chunk, llm_provider)
            except Exception as exc:
                logger.error("Failed to document %s: %s", cname, exc)
                result = {
                    "chunk_name": cname,
                    "generated_docstring": f"*(generation failed: {exc})*",
                    "had_existing_docstring": False,
                    "flagged_as_outdated": False,
                }

            # Track stats
            if result["had_existing_docstring"]:
                had_existing += 1
                if result["flagged_as_outdated"]:
                    flagged += 1
                else:
                    confirmed += 1
            else:
                newly_generated += 1

            # Format markdown
            badge = ""
            if result["had_existing_docstring"]:
                if result["flagged_as_outdated"]:
                    badge = " ⚠️ *outdated*"
                else:
                    badge = " ✅ *confirmed*"
            else:
                badge = " 🆕 *generated*"

            md_lines.append(f"### `{cname}` ({ctype}, L{sl}-{el}){badge}\n")
            md_lines.append(f"{result['generated_docstring']}\n")

            # Progress
            if documented % progress_interval == 0 or documented == total:
                print(f"  [{documented}/{total}]  "
                      f"new={newly_generated}  "
                      f"confirmed={confirmed}  "
                      f"outdated={flagged}")

    # Write output
    md_lines.append("\n---\n")
    elapsed = time.perf_counter() - t_start
    md_lines.append(f"*Generated in {elapsed:.1f}s.*\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n[OK]  Documentation written to {output_path}")

    return {
        "total_chunks_documented": documented,
        "total_files_summarized": files_summarized,
        "had_existing_docstring": had_existing,
        "confirmed_accurate": confirmed,
        "flagged_outdated": flagged,
        "newly_generated": newly_generated,
    }


# ---------------------------------------------------------------------------
# ChromaDB chunk retrieval helper
# ---------------------------------------------------------------------------

def _load_chunks_from_chromadb(
    collection_name: str,
    persist_directory: str = "./chroma_db",
) -> list[dict]:
    """Load all chunks from a ChromaDB collection into plain dicts.

    Parameters:
        collection_name:   Name of the collection.
        persist_directory: Path to the ChromaDB database.

    Returns:
        A list of chunk dictionaries suitable for the functions above.
    """
    from db_client import get_chroma_client
    client = get_chroma_client(persist_directory)
    collection = client.get_collection(collection_name)
    count = collection.count()

    if count == 0:
        return []

    # ChromaDB's get() with no IDs returns all items.
    results = collection.get(include=["documents", "metadatas"])

    chunks: list[dict] = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        chunks.append({
            "source_code": doc,
            "relative_path": meta.get("relative_path", ""),
            "name": meta.get("name", ""),
            "chunk_type": meta.get("chunk_type", ""),
            "language": meta.get("language", ""),
            "parent_class": meta.get("parent_class", "none"),
            "start_line": meta.get("start_line", 0),
            "end_line": meta.get("end_line", 0),
            "docstring_or_comment": meta.get("docstring_or_comment", "none"),
        })

    return chunks


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI: generate documentation for an indexed repository."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Stage 8 -- Generate documentation from indexed code chunks.",
    )
    parser.add_argument(
        "collection_name",
        help="ChromaDB collection name (e.g. 'flask').",
    )
    parser.add_argument(
        "--output",
        default="./GENERATED_DOCS.md",
        help="Output Markdown file path (default: ./GENERATED_DOCS.md).",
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
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit documentation to the first N chunks (for testing).",
    )
    args = parser.parse_args()

    print(f"[..]  Loading chunks from collection '{args.collection_name}' ...")
    chunks = _load_chunks_from_chromadb(args.collection_name, args.chroma_dir)

    if not chunks:
        print("[!]  No chunks found. Ensure the repository has been indexed.")
        raise SystemExit(1)

    print(f"[OK]  Loaded {len(chunks)} chunks.")

    if args.limit:
        chunks = chunks[:args.limit]
        print(f"[!]  Limited to first {args.limit} chunks (--limit).")

    print(f"[OK]  LLM provider: {args.provider}")
    print(f"[..]  Generating documentation ...\n")

    from qa_engine import MissingAPIKeyError
    try:
        report = generate_repo_documentation(
            chunks,
            output_path=args.output,
            llm_provider=args.provider,
        )
    except MissingAPIKeyError as exc:
        print(f"\n[ERR] {exc}")
        raise SystemExit(1)

    # ---- Summary ----
    print(f"\n{'='*60}")
    print("DOCUMENTATION SUMMARY")
    print(f"{'='*60}")
    print(f"  Total chunks documented : {report['total_chunks_documented']}")
    print(f"  Files summarized        : {report['total_files_summarized']}")
    print(f"  Newly generated         : {report['newly_generated']}")
    print(f"  Had existing docstring  : {report['had_existing_docstring']}")
    print(f"    Confirmed accurate    : {report['confirmed_accurate']}")
    print(f"    Flagged as outdated   : {report['flagged_outdated']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
