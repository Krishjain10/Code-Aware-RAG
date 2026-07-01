"""
ast_parser.py -- Stage 2 of the Code-Aware RAG system.

Responsible for:
  1. Configuring tree-sitter parsers for Python, JavaScript, and TypeScript.
  2. Parsing source files discovered by Stage 1 into ASTs.
  3. Counting error nodes to flag files with syntax issues.
  4. Pretty-printing AST summaries for debugging / verification.

Approach:
  Uses the modern tree-sitter >= 0.23 API with per-language wheel packages
  (tree-sitter-python, tree-sitter-javascript, tree-sitter-typescript).
  These ship prebuilt native extensions, so no C compiler or manual grammar
  compilation is required.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from tree_sitter import Language, Parser, Node, Tree
import tree_sitter_python
import tree_sitter_javascript
import tree_sitter_typescript


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class UnsupportedLanguageError(Exception):
    """Raised when an unsupported language string is passed to get_parser.

    Attributes:
        message: Human-readable description including the bad language value.
    """


# ---------------------------------------------------------------------------
# Language registry
# ---------------------------------------------------------------------------

# Map each supported language string to a tree-sitter Language object.
# .jsx files use the JavaScript grammar; .tsx files use the TSX grammar.
_LANGUAGE_OBJECTS: dict[str, Language] = {
    "python": Language(tree_sitter_python.language()),
    "javascript": Language(tree_sitter_javascript.language()),
    "typescript": Language(tree_sitter_typescript.language_typescript()),
}

# TSX is a superset of TypeScript used for .tsx files.  Stage 1 maps .tsx
# to the "typescript" language string, so we use the TSX grammar when
# a file's extension is .tsx.  The _TSX_LANGUAGE constant is kept separate
# so that get_parser always returns the standard TS parser while parse_file
# can upgrade to TSX on a per-file basis.
_TSX_LANGUAGE: Language = Language(tree_sitter_typescript.language_tsx())


# ---------------------------------------------------------------------------
# 1. get_parser
# ---------------------------------------------------------------------------

def get_parser(language: str) -> Parser:
    """Return a configured tree-sitter ``Parser`` for the given language.

    Parameters:
        language: One of ``"python"``, ``"javascript"``, or ``"typescript"``.

    Returns:
        A ``tree_sitter.Parser`` instance ready to parse source bytes.

    Raises:
        UnsupportedLanguageError: If *language* is not one of the three
            supported values.
    """
    lang_obj = _LANGUAGE_OBJECTS.get(language)
    if lang_obj is None:
        supported = ", ".join(sorted(_LANGUAGE_OBJECTS.keys()))
        raise UnsupportedLanguageError(
            f"Language '{language}' is not supported. "
            f"Supported languages: {supported}."
        )
    return Parser(lang_obj)


# ---------------------------------------------------------------------------
# 2. count_error_nodes
# ---------------------------------------------------------------------------

def count_error_nodes(tree: Tree) -> int:
    """Walk a tree-sitter tree and count nodes whose type is ``"ERROR"``.

    Parameters:
        tree: A ``tree_sitter.Tree`` returned by ``Parser.parse()``.

    Returns:
        The number of ERROR nodes found.  Zero means the file parsed
        without any syntax errors detected by tree-sitter.
    """
    count = 0
    cursor = tree.walk()

    # Iterative depth-first traversal using the tree cursor.
    reached_root = False
    while not reached_root:
        if cursor.node.type == "ERROR":
            count += 1
        # Try going to first child.
        if cursor.goto_first_child():
            continue
        # Try going to next sibling.
        if cursor.goto_next_sibling():
            continue
        # Walk back up until we can go to a sibling or reach the root.
        retracing = True
        while retracing:
            if not cursor.goto_parent():
                retracing = False
                reached_root = True
            elif cursor.goto_next_sibling():
                retracing = False

    return count


# ---------------------------------------------------------------------------
# 3. parse_file
# ---------------------------------------------------------------------------

def parse_file(file_info: dict) -> dict:
    """Parse a single source file into a tree-sitter AST.

    Parameters:
        file_info: A dictionary produced by Stage 1's
            ``discover_source_files``, containing at minimum the keys
            ``absolute_path``, ``relative_path``, ``language``, and
            ``size_bytes``.

    Returns:
        A dictionary with the keys:

        - ``relative_path`` (*str*) -- relative path from the repo root.
        - ``language`` (*str*) -- the language string.
        - ``source_bytes`` (*bytes*) -- raw file content (empty on failure).
        - ``tree`` (*Tree | None*) -- the tree-sitter ``Tree``, or ``None``
          if parsing failed.
        - ``parse_success`` (*bool*) -- ``True`` if the file was read and
          parsed without I/O errors.
        - ``error_node_count`` (*int*) -- number of ``ERROR`` nodes in the
          tree, or ``-1`` if the file could not be read at all.
    """
    rel_path: str = file_info["relative_path"]
    language: str = file_info["language"]
    abs_path: str = file_info["absolute_path"]

    # Attempt to read the file as raw bytes.
    try:
        source_bytes = Path(abs_path).read_bytes()
    except (OSError, PermissionError, UnicodeDecodeError) as exc:
        return {
            "relative_path": rel_path,
            "language": language,
            "source_bytes": b"",
            "tree": None,
            "parse_success": False,
            "error_node_count": -1,
        }

    # Select the right parser.  For .tsx files (which Stage 1 maps to
    # "typescript"), use the TSX grammar for better fidelity.
    if abs_path.endswith(".tsx"):
        parser = Parser(_TSX_LANGUAGE)
    else:
        parser = get_parser(language)

    tree: Tree = parser.parse(source_bytes)
    errors = count_error_nodes(tree)

    return {
        "relative_path": rel_path,
        "language": language,
        "source_bytes": source_bytes,
        "tree": tree,
        "parse_success": True,
        "error_node_count": errors,
    }


# ---------------------------------------------------------------------------
# 4. print_tree_summary
# ---------------------------------------------------------------------------

def print_tree_summary(parsed_file: dict, max_depth: int = 3) -> None:
    """Pretty-print the top levels of an AST for human inspection.

    Parameters:
        parsed_file: A dictionary returned by :func:`parse_file`.
        max_depth:   How many levels deep to print (default 3).

    Notes:
        This is a debugging / verification utility.  It is not intended
        for production use in later stages.
    """
    tree: Tree | None = parsed_file.get("tree")
    if tree is None:
        print(f"[!]  No tree available for {parsed_file['relative_path']} "
              "(parse failed).")
        return

    print(f"\n-- AST for: {parsed_file['relative_path']} "
          f"({parsed_file['language']}) --")

    def _walk(node: Node, depth: int) -> None:
        if depth > max_depth:
            return
        indent = "  " * depth
        start = node.start_point
        end = node.end_point
        # start_point / end_point are (row, column) tuples.
        loc = f"L{start[0] + 1}:{start[1]}-L{end[0] + 1}:{end[1]}"
        label = node.type
        if node.child_count == 0 and node.type != node.text.decode("utf-8", errors="replace"):
            # Leaf node -- show the literal text (truncated).
            text = node.text.decode("utf-8", errors="replace")
            if len(text) > 40:
                text = text[:37] + "..."
            label = f'{node.type}: "{text}"'
        print(f"{indent}{label}  [{loc}]")
        for child in node.children:
            _walk(child, depth + 1)

    _walk(tree.root_node, 0)
    print()


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry-point: clone a repo, parse all files, print results."""
    # Import Stage 1 functions.
    from repo_ingest import clone_repository, discover_source_files, RepoCloneError

    parser = argparse.ArgumentParser(
        description="Stage 2 -- Parse discovered source files into ASTs.",
    )
    parser.add_argument(
        "github_url",
        help="Public GitHub repository URL (e.g. https://github.com/owner/repo).",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help=(
            "Destination directory for the clone.  "
            "Defaults to ./cloned_repos/<repo_name>."
        ),
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["python", "javascript", "typescript"],
        help="Languages to discover (default: python javascript typescript).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        help="Max AST depth to show in sample tree summary (default: 3).",
    )
    args = parser.parse_args()

    # Derive a destination from the URL if not provided.
    repo_name = args.github_url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    dest_dir = args.dest or str(Path("cloned_repos") / repo_name)

    # ---- Stage 1: Clone & discover ----
    print(f"[..]  Cloning {args.github_url} -> {dest_dir} ...")
    try:
        local_path = clone_repository(args.github_url, dest_dir)
    except RepoCloneError as exc:
        print(f"[ERR] {exc}")
        raise SystemExit(1)
    print(f"[OK]  Repository ready at: {local_path}\n")

    files = discover_source_files(local_path, languages=args.languages)
    if not files:
        print("[!]  No source files discovered. Nothing to parse.")
        raise SystemExit(0)

    # ---- Stage 2: Parse every file ----
    print(f"[..]  Parsing {len(files)} files ...\n")
    parsed_files: list[dict] = []
    for file_info in files:
        parsed_files.append(parse_file(file_info))

    # ---- Results ----
    succeeded = [p for p in parsed_files if p["parse_success"]]
    failed = [p for p in parsed_files if not p["parse_success"]]
    with_errors = [p for p in succeeded if p["error_node_count"] > 0]

    print("-- Parse Results ---------------------------------------")
    print(f"  Parsed OK    : {len(succeeded)}")
    print(f"  Failed       : {len(failed)}")
    print(f"  With errors  : {len(with_errors)}  (parsed but had ERROR nodes)")
    print("--------------------------------------------------------\n")

    if failed:
        print("[!]  Files that failed to read:")
        for p in failed:
            print(f"       - {p['relative_path']}")
        print()

    if with_errors:
        print("[!]  Files with syntax errors (ERROR nodes):")
        for p in with_errors:
            print(f"       - {p['relative_path']}  "
                  f"({p['error_node_count']} error node(s))")
        print()

    # ---- Sample AST for the first successfully parsed file ----
    if succeeded:
        print("[>>]  Sample AST (first successfully parsed file):")
        print_tree_summary(succeeded[0], max_depth=args.max_depth)


if __name__ == "__main__":
    main()
