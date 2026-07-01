"""
chunk_extractor.py -- Stage 3 of the Code-Aware RAG system.

Responsible for:
  1. Walking tree-sitter ASTs produced by Stage 2 (ast_parser.py).
  2. Extracting every function, method, and class definition as a
     self-contained CodeChunk with rich metadata.
  3. Validating the extracted chunks for downstream quality assurance.

This module does NOT perform embedding or vector storage -- that is Stage 4.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tree_sitter import Node, Tree

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class CodeChunk:
    """A single, self-contained unit of code extracted from an AST.

    Fields:
        chunk_id:            Deterministic id (SHA-256 of relative_path +
                             start_line + end_line).
        relative_path:       Path relative to the repository root.
        language:            One of ``"python"``, ``"javascript"``,
                             ``"typescript"``.
        chunk_type:          ``"function"``, ``"method"``, or ``"class"``.
        name:                The declared name, or ``"anonymous"`` if it
                             cannot be determined.
        parent_class:        The enclosing class name when *chunk_type* is
                             ``"method"``; ``None`` otherwise.
        start_line:          1-indexed start line in the source file.
        end_line:            1-indexed inclusive end line.
        source_code:         Exact source text extracted via byte offsets
                             from the original file.
        docstring_or_comment: Leading docstring (Python) or preceding comment
                             block (JS/TS), if present.
    """

    chunk_id: str
    relative_path: str
    language: str
    chunk_type: str          # "function" | "method" | "class"
    name: str
    parent_class: str | None
    start_line: int
    end_line: int
    source_code: str
    docstring_or_comment: str | None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk_id(relative_path: str, start_line: int, end_line: int) -> str:
    """Produce a deterministic, stable chunk id.

    Parameters:
        relative_path: File path relative to the repo root.
        start_line:    1-indexed start line.
        end_line:      1-indexed end line.

    Returns:
        A hex SHA-256 digest (64 chars) of the canonical key.
    """
    key = f"{relative_path}:{start_line}:{end_line}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _node_source(node: Node, source_bytes: bytes) -> str:
    """Extract the exact source text for *node* using byte offsets.

    Parameters:
        node:         A tree-sitter ``Node``.
        source_bytes: The raw bytes of the file.

    Returns:
        The decoded source text (UTF-8, with replacement for bad bytes).
    """
    return source_bytes[node.start_byte:node.end_byte].decode(
        "utf-8", errors="replace"
    )


def _node_name(node: Node, language: str) -> str:
    """Extract the declared name from a function / class definition node.

    Parameters:
        node:     A tree-sitter ``Node`` representing a definition.
        language: The language string for context.

    Returns:
        The identifier text, or ``"anonymous"`` if none was found.
    """
    # Python: identifier child
    # JS/TS classes: identifier or type_identifier child
    # JS/TS functions: identifier child
    for child in node.children:
        if child.type in ("identifier", "type_identifier", "property_identifier"):
            return child.text.decode("utf-8", errors="replace")
    return "anonymous"


# ---------------------------------------------------------------------------
# Docstring / comment extraction
# ---------------------------------------------------------------------------

def _extract_python_docstring(node: Node, source_bytes: bytes) -> str | None:
    """Return the docstring of a Python function/class node, if present.

    Python docstrings are the first ``expression_statement`` containing a
    ``string`` in the function / class ``block``.

    Parameters:
        node:         The ``function_definition`` or ``class_definition`` node.
        source_bytes: The raw file bytes.

    Returns:
        The docstring text (with quotes), or ``None``.
    """
    # Find the 'block' child.
    block = None
    for child in node.children:
        if child.type == "block":
            block = child
            break
    if block is None:
        return None

    # First statement in the block should be an expression_statement
    # containing a string literal.
    for child in block.children:
        if child.type == "expression_statement":
            for grandchild in child.children:
                if grandchild.type == "string":
                    return _node_source(grandchild, source_bytes).strip()
            break  # Only check the very first expression_statement.
        elif child.type == "comment":
            continue  # skip inline comments before docstring
        else:
            break  # first real statement wasn't a docstring
    return None


def _extract_preceding_comment(node: Node, source_bytes: bytes) -> str | None:
    """Return the comment block immediately preceding a JS/TS node.

    Walks backward through siblings to collect contiguous ``comment`` nodes.

    Parameters:
        node:         The definition node.
        source_bytes: The raw file bytes.

    Returns:
        The concatenated comment text, or ``None``.
    """
    comments: list[str] = []
    sibling = node.prev_sibling

    # For exported functions, the comment may precede the export_statement.
    # We also check the parent's previous sibling in that case.
    if sibling is None and node.parent and node.parent.type == "export_statement":
        sibling = node.parent.prev_sibling

    while sibling is not None and sibling.type == "comment":
        comments.append(_node_source(sibling, source_bytes).strip())
        sibling = sibling.prev_sibling

    if comments:
        comments.reverse()
        return "\n".join(comments)
    return None


# ---------------------------------------------------------------------------
# Node-type mappings per language
# ---------------------------------------------------------------------------

# These are the tree-sitter node types we recognise as extractable
# definitions.  Verified against actual parsed output (see
# NODE_TYPE_MAPPING.md).

_FUNC_NODE_TYPES: dict[str, set[str]] = {
    "python":     {"function_definition"},
    "javascript": {"function_declaration"},
    "typescript": {"function_declaration"},
}

_CLASS_NODE_TYPES: dict[str, set[str]] = {
    "python":     {"class_definition"},
    "javascript": {"class_declaration"},
    "typescript": {"class_declaration"},
}

_METHOD_NODE_TYPES: dict[str, set[str]] = {
    # Python methods are function_definition nodes nested inside a class.
    # JS/TS methods are method_definition nodes inside class_body.
    "python":     {"function_definition"},
    "javascript": {"method_definition"},
    "typescript": {"method_definition"},
}

# Arrow functions assigned to variables (lexical_declaration → variable_declarator → arrow_function).
_ARROW_FUNC_CONTAINER = "lexical_declaration"
_ARROW_FUNC_TYPE = "arrow_function"


# ---------------------------------------------------------------------------
# Core extraction logic
# ---------------------------------------------------------------------------

def _find_arrow_name(var_declarator: Node) -> str:
    """Extract the variable name from a ``variable_declarator`` node.

    Parameters:
        var_declarator: A tree-sitter ``variable_declarator`` node.

    Returns:
        The identifier text, or ``"anonymous"``.
    """
    for child in var_declarator.children:
        if child.type == "identifier":
            return child.text.decode("utf-8", errors="replace")
    return "anonymous"


def _extract_from_class(
    class_node: Node,
    source_bytes: bytes,
    relative_path: str,
    language: str,
) -> list[CodeChunk]:
    """Extract the class chunk AND each method chunk within it.

    Parameters:
        class_node:    A class definition / declaration node.
        source_bytes:  Raw file bytes.
        relative_path: File path relative to repo root.
        language:      Language string.

    Returns:
        A list starting with one class-level chunk, followed by one chunk
        per method found inside the class.
    """
    chunks: list[CodeChunk] = []
    class_name = _node_name(class_node, language)

    # --- class-level chunk ---
    start_line = class_node.start_point[0] + 1
    end_line = class_node.end_point[0] + 1

    doc: str | None = None
    if language == "python":
        doc = _extract_python_docstring(class_node, source_bytes)
    else:
        doc = _extract_preceding_comment(class_node, source_bytes)

    chunks.append(CodeChunk(
        chunk_id=_make_chunk_id(relative_path, start_line, end_line),
        relative_path=relative_path,
        language=language,
        chunk_type="class",
        name=class_name,
        parent_class=None,
        start_line=start_line,
        end_line=end_line,
        source_code=_node_source(class_node, source_bytes),
        docstring_or_comment=doc,
    ))

    # --- method-level chunks ---
    method_types = _METHOD_NODE_TYPES.get(language, set())
    _walk_for_methods(class_node, class_name, method_types, source_bytes,
                      relative_path, language, chunks)

    return chunks


def _walk_for_methods(
    node: Node,
    class_name: str,
    method_types: set[str],
    source_bytes: bytes,
    relative_path: str,
    language: str,
    chunks: list[CodeChunk],
) -> None:
    """Recursively find method definitions inside a class node.

    For Python, methods are ``function_definition`` nodes nested inside
    ``block`` children.  They may also be wrapped in
    ``decorated_definition``.

    For JS/TS, methods are ``method_definition`` nodes inside ``class_body``.

    Parameters:
        node:          Current node being walked.
        class_name:    Name of the enclosing class.
        method_types:  Set of node type strings to match.
        source_bytes:  Raw file bytes.
        relative_path: File path relative to repo root.
        language:      Language string.
        chunks:        Accumulator list (mutated in place).
    """
    for child in node.children:
        actual_node = child

        # Python: unwrap decorated_definition to get the inner
        # function_definition.
        if language == "python" and child.type == "decorated_definition":
            inner = None
            for gc in child.children:
                if gc.type in method_types:
                    inner = gc
                    break
            if inner is not None:
                # Use the decorated_definition as the span (includes
                # decorator lines) but extract name from inner.
                m_name = _node_name(inner, language)
                m_start = child.start_point[0] + 1
                m_end = child.end_point[0] + 1
                doc = _extract_python_docstring(inner, source_bytes)
                chunks.append(CodeChunk(
                    chunk_id=_make_chunk_id(relative_path, m_start, m_end),
                    relative_path=relative_path,
                    language=language,
                    chunk_type="method",
                    name=m_name,
                    parent_class=class_name,
                    start_line=m_start,
                    end_line=m_end,
                    source_code=_node_source(child, source_bytes),
                    docstring_or_comment=doc,
                ))
            continue  # Don't recurse further into decorated_definition.

        if child.type in method_types:
            m_name = _node_name(child, language)
            m_start = child.start_point[0] + 1
            m_end = child.end_point[0] + 1

            doc: str | None = None
            if language == "python":
                doc = _extract_python_docstring(child, source_bytes)
            else:
                doc = _extract_preceding_comment(child, source_bytes)

            chunks.append(CodeChunk(
                chunk_id=_make_chunk_id(relative_path, m_start, m_end),
                relative_path=relative_path,
                language=language,
                chunk_type="method",
                name=m_name,
                parent_class=class_name,
                start_line=m_start,
                end_line=m_end,
                source_code=_node_source(child, source_bytes),
                docstring_or_comment=doc,
            ))
        else:
            # Recurse into block / class_body etc.
            _walk_for_methods(child, class_name, method_types, source_bytes,
                              relative_path, language, chunks)


def _extract_top_level(
    root: Node,
    source_bytes: bytes,
    relative_path: str,
    language: str,
) -> list[CodeChunk]:
    """Walk the AST to find function, class, and method definitions.

    Handles:
      - Top-level function definitions (including ``async``, decorated).
      - Top-level class definitions (delegates to ``_extract_from_class``).
      - Arrow functions assigned to variables (``const f = () => ...``).
      - ``export_statement`` wrappers in JS/TS.
      - **Recursive descent** into unrecognised wrapper nodes (IIFEs,
        ``module.exports``, call expressions, etc.) so that definitions
        nested inside structural wrappers are discovered.

    The recursion is bounded because each recognised definition handler
    returns immediately after extraction — function/class bodies are
    never re-entered, so nested helper functions inside an already-
    extracted function are not duplicated.

    Parameters:
        root:          The tree's root node.
        source_bytes:  Raw file bytes.
        relative_path: File path relative to repo root.
        language:      Language string.

    Returns:
        A list of all CodeChunks extracted from this file.
    """
    chunks: list[CodeChunk] = []
    func_types = _FUNC_NODE_TYPES.get(language, set())
    class_types = _CLASS_NODE_TYPES.get(language, set())

    def _process_node(node: Node) -> None:
        """Process one node that may be a definition."""

        # --- Python decorated_definition wrapper ---
        if language == "python" and node.type == "decorated_definition":
            inner = None
            for child in node.children:
                if child.type in func_types:
                    inner = child
                    break
                if child.type in class_types:
                    inner = child
                    break
            if inner is not None:
                if inner.type in class_types:
                    # Decorated class: extract the decorated_definition span.
                    class_chunks = _extract_from_class(
                        inner, source_bytes, relative_path, language
                    )
                    # Fix the class chunk's span to include decorators.
                    if class_chunks:
                        cc = class_chunks[0]
                        d_start = node.start_point[0] + 1
                        d_end = node.end_point[0] + 1
                        class_chunks[0] = CodeChunk(
                            chunk_id=_make_chunk_id(relative_path, d_start, d_end),
                            relative_path=cc.relative_path,
                            language=cc.language,
                            chunk_type=cc.chunk_type,
                            name=cc.name,
                            parent_class=cc.parent_class,
                            start_line=d_start,
                            end_line=d_end,
                            source_code=_node_source(node, source_bytes),
                            docstring_or_comment=cc.docstring_or_comment,
                        )
                    chunks.extend(class_chunks)
                else:
                    # Decorated function.
                    f_name = _node_name(inner, language)
                    f_start = node.start_point[0] + 1
                    f_end = node.end_point[0] + 1
                    doc = _extract_python_docstring(inner, source_bytes)
                    chunks.append(CodeChunk(
                        chunk_id=_make_chunk_id(relative_path, f_start, f_end),
                        relative_path=relative_path,
                        language=language,
                        chunk_type="function",
                        name=f_name,
                        parent_class=None,
                        start_line=f_start,
                        end_line=f_end,
                        source_code=_node_source(node, source_bytes),
                        docstring_or_comment=doc,
                    ))
            return

        # --- Class definitions ---
        if node.type in class_types:
            chunks.extend(
                _extract_from_class(node, source_bytes, relative_path, language)
            )
            return

        # --- Top-level function definitions ---
        if node.type in func_types:
            f_name = _node_name(node, language)
            f_start = node.start_point[0] + 1
            f_end = node.end_point[0] + 1

            doc: str | None = None
            if language == "python":
                doc = _extract_python_docstring(node, source_bytes)
            else:
                doc = _extract_preceding_comment(node, source_bytes)

            chunks.append(CodeChunk(
                chunk_id=_make_chunk_id(relative_path, f_start, f_end),
                relative_path=relative_path,
                language=language,
                chunk_type="function",
                name=f_name,
                parent_class=None,
                start_line=f_start,
                end_line=f_end,
                source_code=_node_source(node, source_bytes),
                docstring_or_comment=doc,
            ))
            return

        # --- Arrow functions assigned to variables (JS/TS) ---
        if (language in ("javascript", "typescript")
                and node.type == _ARROW_FUNC_CONTAINER):
            for child in node.children:
                if child.type == "variable_declarator":
                    arrow = None
                    for gc in child.children:
                        if gc.type == _ARROW_FUNC_TYPE:
                            arrow = gc
                            break
                    if arrow is not None:
                        a_name = _find_arrow_name(child)
                        # Use the full lexical_declaration as the span
                        # so the chunk includes `const name = ...`.
                        a_start = node.start_point[0] + 1
                        a_end = node.end_point[0] + 1
                        doc = _extract_preceding_comment(node, source_bytes)
                        chunks.append(CodeChunk(
                            chunk_id=_make_chunk_id(relative_path, a_start, a_end),
                            relative_path=relative_path,
                            language=language,
                            chunk_type="function",
                            name=a_name,
                            parent_class=None,
                            start_line=a_start,
                            end_line=a_end,
                            source_code=_node_source(node, source_bytes),
                            docstring_or_comment=doc,
                        ))
            return

        # --- export_statement wrapper (JS/TS) ---
        if (language in ("javascript", "typescript")
                and node.type == "export_statement"):
            for child in node.children:
                if child.type in func_types or child.type in class_types:
                    _process_node(child)
                elif child.type == _ARROW_FUNC_CONTAINER:
                    _process_node(child)
            return

        # --- Fallback: recurse into unrecognised wrapper nodes ---
        # If none of the handlers above matched, this node is a
        # structural wrapper (expression_statement, call_expression,
        # parenthesized_expression, statement_block, etc.).  Recurse
        # into its children so we can find definitions nested inside
        # IIFEs like:  (() => { function foo() {} })()
        #
        # This is safe because every handler above returns immediately
        # after extracting a definition — we never descend into the
        # body of an already-extracted function or class.
        for child in node.children:
            _process_node(child)

    # Walk immediate children of the root to start the traversal.
    for child in root.children:
        _process_node(child)

    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_chunks(parsed_file: dict) -> list[CodeChunk]:
    """Extract all function, method, and class chunks from a parsed file.

    Parameters:
        parsed_file: A dictionary returned by ``ast_parser.parse_file``,
                     containing ``tree``, ``source_bytes``, ``language``,
                     ``relative_path``, and ``parse_success``.

    Returns:
        A list of :class:`CodeChunk` instances.  May be empty for files
        with no functions or classes (e.g. a constants-only module).

    Notes:
        Files where ``parse_success`` is ``False`` are skipped with a
        warning logged; an empty list is returned.
    """
    if not parsed_file.get("parse_success", False):
        logger.warning(
            "Skipping %s: parse_success is False.",
            parsed_file.get("relative_path", "<unknown>"),
        )
        return []

    tree: Tree = parsed_file["tree"]
    source_bytes: bytes = parsed_file["source_bytes"]
    language: str = parsed_file["language"]
    relative_path: str = parsed_file["relative_path"]

    return _extract_top_level(
        tree.root_node, source_bytes, relative_path, language
    )


def extract_chunks_for_repo(parsed_files: list[dict]) -> list[CodeChunk]:
    """Run :func:`extract_chunks` across every parsed file.

    Parameters:
        parsed_files: A list of dictionaries from ``ast_parser.parse_file``.

    Returns:
        The combined list of all :class:`CodeChunk` instances across the
        entire repository.
    """
    all_chunks: list[CodeChunk] = []
    for pf in parsed_files:
        all_chunks.extend(extract_chunks(pf))
    return all_chunks


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_chunks(chunks: list[CodeChunk]) -> dict:
    """Run basic sanity checks on the extracted chunks.

    Parameters:
        chunks: A list of :class:`CodeChunk` instances.

    Returns:
        A dictionary with the keys:

        - ``total_chunks``             (*int*)  -- total count.
        - ``chunks_by_type``           (*dict*) -- ``{"function": N, ...}``.
        - ``chunks_missing_docstring`` (*int*)  -- count with no docstring.
        - ``chunks_with_empty_source`` (*int*)  -- should always be 0.
        - ``duplicate_chunk_ids``      (*int*)  -- should always be 0.
    """
    by_type: dict[str, int] = {}
    missing_doc = 0
    empty_source = 0
    seen_ids: set[str] = set()
    duplicates = 0

    for chunk in chunks:
        by_type[chunk.chunk_type] = by_type.get(chunk.chunk_type, 0) + 1

        if not chunk.docstring_or_comment:
            missing_doc += 1

        if not chunk.source_code.strip():
            empty_source += 1

        if chunk.chunk_id in seen_ids:
            duplicates += 1
        else:
            seen_ids.add(chunk.chunk_id)

    return {
        "total_chunks": len(chunks),
        "chunks_by_type": by_type,
        "chunks_missing_docstring": missing_doc,
        "chunks_with_empty_source": empty_source,
        "duplicate_chunk_ids": duplicates,
    }


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """Full pipeline: clone -> discover -> parse -> extract -> validate."""
    from repo_ingest import clone_repository, discover_source_files, RepoCloneError
    from ast_parser import parse_file

    parser = argparse.ArgumentParser(
        description="Stage 3 -- Extract code chunks from parsed ASTs.",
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
    args = parser.parse_args()

    repo_name = args.github_url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    dest_dir = args.dest or str(Path("cloned_repos") / repo_name)

    # 1. Clone
    print(f"[..]  Cloning {args.github_url} -> {dest_dir} ...")
    try:
        local_path = clone_repository(args.github_url, dest_dir)
    except RepoCloneError as exc:
        print(f"[ERR] {exc}")
        raise SystemExit(1)
    print(f"[OK]  Repository ready at: {local_path}\n")

    # 2. Discover
    files = discover_source_files(local_path, languages=args.languages)
    print(f"[OK]  Discovered {len(files)} source files.\n")

    # 3. Parse
    print("[..]  Parsing files ...")
    parsed_files: list[dict] = [parse_file(f) for f in files]
    ok_count = sum(1 for p in parsed_files if p["parse_success"])
    print(f"[OK]  Parsed {ok_count}/{len(parsed_files)} files successfully.\n")

    # 4. Extract chunks
    print("[..]  Extracting chunks ...")
    chunks = extract_chunks_for_repo(parsed_files)
    print(f"[OK]  Extracted {len(chunks)} chunks.\n")

    # 5. Validate
    report = validate_chunks(chunks)
    print("-- Validation Report -----------------------------------")
    print(f"  Total chunks           : {report['total_chunks']}")
    for ctype, count in sorted(report["chunks_by_type"].items()):
        print(f"    {ctype:>10}           : {count}")
    print(f"  Missing docstring      : {report['chunks_missing_docstring']}")
    print(f"  Empty source (BAD)     : {report['chunks_with_empty_source']}")
    print(f"  Duplicate IDs (BAD)    : {report['duplicate_chunk_ids']}")
    print("--------------------------------------------------------\n")

    # 6. Show 3 example chunks
    examples = chunks[:3]
    if examples:
        print(f"[>>]  Example chunks ({len(examples)}):\n")
        for i, chunk in enumerate(examples, 1):
            lines = chunk.source_code.splitlines()
            preview = "\n".join(lines[:5])
            if len(lines) > 5:
                preview += f"\n    ... ({len(lines) - 5} more lines)"
            print(f"  --- Chunk {i} ---")
            print(f"  Name         : {chunk.name}")
            print(f"  Type         : {chunk.chunk_type}")
            print(f"  Parent class : {chunk.parent_class or '(none)'}")
            print(f"  Lines        : {chunk.start_line}-{chunk.end_line}")
            print(f"  File         : {chunk.relative_path}")
            print(f"  Docstring    : {chunk.docstring_or_comment or '(none)'}")
            print(f"  Source (first 5 lines):")
            for line in preview.splitlines():
                print(f"    {line}")
            print()
    else:
        print("[!]  No chunks extracted.")


if __name__ == "__main__":
    main()
