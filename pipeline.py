"""
pipeline.py -- Stage 6 of the Code-Aware RAG system.

End-to-end integration pipeline that composes Stages 1-4:
  clone -> discover -> parse -> extract -> validate -> embed -> store

Includes progress reporting, memory-conscious iterative processing,
and a post-pipeline integration check that validates stored data against
the actual files on disk.
"""

from __future__ import annotations

import argparse
import logging
import random
import textwrap
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_time(seconds: float) -> str:
    """Return a human-friendly duration string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.1f}s"


# ---------------------------------------------------------------------------
# 1. run_full_pipeline
# ---------------------------------------------------------------------------

def run_full_pipeline(
    github_url: str,
    collection_name: str | None = None,
    persist_directory: str = "./chroma_db",
    dest_dir: str | None = None,
    languages: list[str] | None = None,
    batch_size: int = 32,
) -> dict:
    """Run the complete RAG indexing pipeline (Stages 1-4).

    Parameters:
        github_url:        Public GitHub repository URL.
        collection_name:   ChromaDB collection name.  If ``None``, derived
                           automatically from the repo URL.
        persist_directory: Path to the ChromaDB on-disk database.
        dest_dir:          Clone destination.  Defaults to
                           ``./cloned_repos/<repo_name>``.
        languages:         Languages to discover.  Defaults to
                           ``["python", "javascript", "typescript"]``.
        batch_size:        Embedding batch size.

    Returns:
        A summary dictionary with keys:

        - ``repo_url``                 (*str*)
        - ``repo_local_path``          (*str*)
        - ``collection_name``          (*str*)
        - ``total_files_discovered``   (*int*)
        - ``total_files_parsed_ok``    (*int*)
        - ``total_files_parse_errors`` (*int*)
        - ``parse_error_rate``         (*str*)  -- e.g. ``"2.5%"``
        - ``total_chunks_extracted``   (*int*)
        - ``chunks_by_type``           (*dict*)
        - ``total_chunks_embedded``    (*int*)
        - ``total_chunks_stored``      (*int*)
        - ``wall_clock_seconds``       (*float*)
        - ``wall_clock_human``         (*str*)
    """
    from repo_ingest import clone_repository, discover_source_files, RepoCloneError
    from ast_parser import parse_file
    from chunk_extractor import extract_chunks, extract_chunks_for_repo, validate_chunks, CodeChunk
    from embed_and_store import load_embedding_model, embed_chunks, store_in_chromadb, get_loaded_model_name

    import chromadb

    if languages is None:
        languages = ["python", "javascript", "typescript"]

    t_start = time.perf_counter()

    # ---- Derive names ----
    repo_name = github_url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    if dest_dir is None:
        dest_dir = str(Path("cloned_repos") / repo_name)
    if collection_name is None:
        from repo_check import derive_collection_name
        collection_name = derive_collection_name(github_url)

    # ================================================================
    # STAGE 1: Clone & Discover
    # ================================================================
    print(f"\n{'='*60}")
    print("STAGE 1: Clone & Discover")
    print(f"{'='*60}")
    print(f"[..]  Cloning {github_url} -> {dest_dir} ...")
    try:
        local_path = clone_repository(github_url, dest_dir)
    except RepoCloneError as exc:
        print(f"[ERR] Clone failed: {exc}")
        raise

    files = discover_source_files(local_path, languages=languages)
    total_discovered = len(files)
    print(f"[OK]  Repository at: {local_path}")
    print(f"[OK]  Discovered {total_discovered} source files.")

    if total_discovered == 0:
        elapsed = time.perf_counter() - t_start
        print("[!]  No source files found. Pipeline complete (nothing to do).")
        return {
            "repo_url": github_url,
            "repo_local_path": local_path,
            "collection_name": collection_name,
            "total_files_discovered": 0,
            "total_files_parsed_ok": 0,
            "total_files_parse_errors": 0,
            "parse_error_rate": "0.0%",
            "total_chunks_extracted": 0,
            "chunks_by_type": {},
            "total_chunks_embedded": 0,
            "total_chunks_stored": 0,
            "wall_clock_seconds": elapsed,
            "wall_clock_human": _format_time(elapsed),
        }

    # ================================================================
    # STAGE 2 + 3: Parse & Extract (iterative / streaming)
    # ================================================================
    print(f"\n{'='*60}")
    print("STAGE 2-3: Parse & Extract Chunks")
    print(f"{'='*60}")

    all_chunks: list[CodeChunk] = []
    parsed_ok = 0
    parsed_fail = 0
    files_with_errors = 0  # parsed OK but had ERROR nodes
    progress_interval = max(1, total_discovered // 4, 25)

    for idx, file_info in enumerate(files, 1):
        # Parse (Stage 2)
        parsed = parse_file(file_info)

        if not parsed["parse_success"]:
            parsed_fail += 1
        else:
            parsed_ok += 1
            if parsed.get("error_node_count", 0) > 0:
                files_with_errors += 1

            # Extract (Stage 3) — immediately, then discard parsed data
            file_chunks = extract_chunks(parsed)
            all_chunks.extend(file_chunks)

        # Progress reporting
        if idx % progress_interval == 0 or idx == total_discovered:
            print(f"  [{idx}/{total_discovered}]  "
                  f"parsed_ok={parsed_ok}  failed={parsed_fail}  "
                  f"chunks_so_far={len(all_chunks)}")

    # Surface high error rate prominently
    error_rate = (parsed_fail / total_discovered) * 100 if total_discovered > 0 else 0.0
    error_rate_str = f"{error_rate:.1f}%"

    print(f"\n[OK]  Parse complete: {parsed_ok} OK, {parsed_fail} failed "
          f"({error_rate_str} failure rate).")
    if files_with_errors > 0:
        print(f"[!]  {files_with_errors} file(s) parsed with ERROR nodes "
              "(syntax issues).")

    if error_rate > 10:
        print(f"\n[WARNING] Parse failure rate is {error_rate_str} (>10%). "
              "This is unusually high -- check if the repository contains "
              "generated, minified, or non-standard files.")

    # Validate chunks
    report = validate_chunks(all_chunks)
    total_chunks = report["total_chunks"]
    print(f"[OK]  Extracted {total_chunks} chunks.")
    for ctype, count in sorted(report["chunks_by_type"].items()):
        print(f"        {ctype:>10}: {count}")
    if report["chunks_with_empty_source"] > 0:
        print(f"[WARNING] {report['chunks_with_empty_source']} chunk(s) "
              "have empty source code!")
    if report["duplicate_chunk_ids"] > 0:
        print(f"[WARNING] {report['duplicate_chunk_ids']} duplicate chunk ID(s)!")

    if total_chunks == 0:
        elapsed = time.perf_counter() - t_start
        print("[!]  No chunks extracted. Pipeline complete.")
        return {
            "repo_url": github_url,
            "repo_local_path": local_path,
            "collection_name": collection_name,
            "total_files_discovered": total_discovered,
            "total_files_parsed_ok": parsed_ok,
            "total_files_parse_errors": parsed_fail,
            "parse_error_rate": error_rate_str,
            "total_chunks_extracted": 0,
            "chunks_by_type": report["chunks_by_type"],
            "total_chunks_embedded": 0,
            "total_chunks_stored": 0,
            "wall_clock_seconds": elapsed,
            "wall_clock_human": _format_time(elapsed),
        }

    # ================================================================
    # STAGE 4: Embed & Store
    # ================================================================
    print(f"\n{'='*60}")
    print("STAGE 4: Embed & Store")
    print(f"{'='*60}")

    print("[..]  Loading embedding model ...")
    load_embedding_model()
    model_name = get_loaded_model_name()
    print(f"[OK]  Model: {model_name}")

    print(f"[..]  Embedding {total_chunks} chunks (batch_size={batch_size}) ...")
    embedded = embed_chunks(all_chunks, batch_size=batch_size)
    total_embedded = len(embedded)
    print(f"[OK]  Embedded {total_embedded} chunks.")

    # Verify dimensionality
    dims = {len(e["embedding"]) for e in embedded}
    if len(dims) == 1:
        dim = dims.pop()
        print(f"[OK]  Embedding dimensionality: {dim}")
    else:
        print(f"[WARNING] Inconsistent embedding dimensions: {dims}")

    print(f"[..]  Storing in ChromaDB collection '{collection_name}' ...")
    store_in_chromadb(embedded, collection_name, persist_directory=persist_directory)

    # Verify stored count
    from db_client import get_chroma_client
    client = get_chroma_client(persist_directory)
    collection = client.get_collection(collection_name)
    stored_count = collection.count()
    print(f"[OK]  Collection '{collection_name}' now contains {stored_count} items.")

    elapsed = time.perf_counter() - t_start

    # ================================================================
    # Summary
    # ================================================================
    summary = {
        "repo_url": github_url,
        "repo_local_path": local_path,
        "collection_name": collection_name,
        "total_files_discovered": total_discovered,
        "total_files_parsed_ok": parsed_ok,
        "total_files_parse_errors": parsed_fail,
        "parse_error_rate": error_rate_str,
        "total_chunks_extracted": total_chunks,
        "chunks_by_type": report["chunks_by_type"],
        "total_chunks_embedded": total_embedded,
        "total_chunks_stored": stored_count,
        "wall_clock_seconds": elapsed,
        "wall_clock_human": _format_time(elapsed),
    }

    print(f"\n{'='*60}")
    print("PIPELINE SUMMARY")
    print(f"{'='*60}")
    for k, v in summary.items():
        if k == "chunks_by_type":
            print(f"  {k:30s}: ", end="")
            print(", ".join(f"{ct}={n}" for ct, n in sorted(v.items())))
        else:
            print(f"  {k:30s}: {v}")
    print(f"{'='*60}\n")

    return summary


# ---------------------------------------------------------------------------
# 2. run_integration_check
# ---------------------------------------------------------------------------

def run_integration_check(
    collection_name: str,
    persist_directory: str = "./chroma_db",
    repo_local_path: str | None = None,
    num_samples: int = 3,
) -> dict:
    """Validate stored ChromaDB data against actual files on disk.

    Parameters:
        collection_name:   ChromaDB collection to check.
        persist_directory: Path to the ChromaDB database.
        repo_local_path:   Path to the cloned repo on disk.  If ``None``,
                           the function attempts to infer it from metadata.
        num_samples:       Number of random chunks to spot-check (default 3).

    Returns:
        A dictionary with:

        - ``count_check_passed``   (*bool*)
        - ``expected_count``       (*int | None*)
        - ``actual_count``         (*int*)
        - ``samples_checked``      (*int*)
        - ``samples_passed``       (*int*)
        - ``sample_details``       (*list[dict]*)
        - ``all_passed``           (*bool*)
    """
    import chromadb

    print(f"\n{'='*60}")
    print("INTEGRATION CHECK")
    print(f"{'='*60}")

    from db_client import get_chroma_client
    client = get_chroma_client(persist_directory)
    collection = client.get_collection(collection_name)
    actual_count = collection.count()
    print(f"[OK]  Collection '{collection_name}' has {actual_count} items.")

    # Retrieve all IDs so we can pick random samples
    all_ids = collection.get(include=[])["ids"]

    if len(all_ids) == 0:
        print("[!]  Collection is empty. Cannot run integration check.")
        return {
            "count_check_passed": False,
            "expected_count": None,
            "actual_count": 0,
            "samples_checked": 0,
            "samples_passed": 0,
            "sample_details": [],
            "all_passed": False,
        }

    # Pick random samples
    sample_ids = random.sample(all_ids, min(num_samples, len(all_ids)))
    sample_results = collection.get(
        ids=sample_ids,
        include=["documents", "metadatas"],
    )

    samples_passed = 0
    sample_details: list[dict] = []

    for chunk_id, stored_source, meta in zip(
        sample_results["ids"],
        sample_results["documents"],
        sample_results["metadatas"],
    ):
        rel_path = meta.get("relative_path", "")
        start_line = meta.get("start_line", 0)
        end_line = meta.get("end_line", 0)
        name = meta.get("name", "?")

        # Determine the repo root.  Try the provided path first, then
        # fall back to common conventions.
        file_path = None
        if repo_local_path:
            candidate = Path(repo_local_path) / rel_path
            if candidate.exists():
                file_path = candidate

        if file_path is None:
            # Try ./cloned_repos/<collection_name-ish>
            for p in Path("cloned_repos").iterdir() if Path("cloned_repos").exists() else []:
                candidate = p / rel_path
                if candidate.exists():
                    file_path = candidate
                    break

        detail: dict[str, Any] = {
            "chunk_id": chunk_id[:16] + "...",
            "name": name,
            "relative_path": rel_path,
            "lines": f"{start_line}-{end_line}",
            "match": False,
            "reason": "",
        }

        if file_path is None or not file_path.exists():
            detail["reason"] = f"File not found on disk: {rel_path}"
            print(f"  [FAIL] {name} ({rel_path}) -- file not found on disk.")
        else:
            try:
                # Read the file in binary mode and decode, so we get
                # the same raw content that tree-sitter saw.
                raw_bytes = file_path.read_bytes()
                file_text = raw_bytes.decode("utf-8", errors="replace")
                file_lines = file_text.splitlines()
                # start_line and end_line are 1-indexed, inclusive.
                extracted = "\n".join(file_lines[start_line - 1 : end_line])

                # Tree-sitter byte-offset extraction starts at the
                # node's column offset.  For indented code (e.g. a
                # method at column 4), only the FIRST line of the
                # stored source loses leading whitespace; subsequent
                # lines keep their absolute indent from the file.
                #
                # To compare fairly, we detect the indent offset from
                # the first file line and prepend it to the stored
                # source's first line, so both texts are in the same
                # coordinate space.
                stored_norm = stored_source.replace("\r\n", "\n").rstrip("\n")
                extracted_norm = extracted.replace("\r\n", "\n").rstrip("\n")

                if stored_norm != extracted_norm:
                    # Try prepending detected indent to first stored line
                    first_file_line = file_lines[start_line - 1] if start_line - 1 < len(file_lines) else ""
                    indent = len(first_file_line) - len(first_file_line.lstrip())
                    if indent > 0:
                        stored_lines_list = stored_norm.splitlines()
                        stored_lines_list[0] = " " * indent + stored_lines_list[0]
                        stored_norm = "\n".join(stored_lines_list)

                if stored_norm == extracted_norm:
                    detail["match"] = True
                    samples_passed += 1
                    print(f"  [PASS] {name} ({rel_path}, L{start_line}-{end_line})")
                else:
                    # Show first difference for debugging
                    stored_lines_dbg = stored_norm.splitlines()
                    extracted_lines_dbg = extracted_norm.splitlines()
                    diff_line = -1
                    for li, (a, b) in enumerate(zip(stored_lines_dbg, extracted_lines_dbg)):
                        if a != b:
                            diff_line = li + 1
                            break
                    if diff_line == -1 and len(stored_lines_dbg) != len(extracted_lines_dbg):
                        diff_line = min(len(stored_lines_dbg), len(extracted_lines_dbg)) + 1

                    detail["reason"] = (
                        f"Content mismatch at line ~{diff_line}. "
                        f"Stored has {len(stored_lines_dbg)} lines, "
                        f"file has {len(extracted_lines_dbg)} lines."
                    )
                    print(f"  [FAIL] {name} ({rel_path}, L{start_line}-{end_line}) "
                          f"-- {detail['reason']}")
            except Exception as exc:
                detail["reason"] = f"Error reading file: {exc}"
                print(f"  [FAIL] {name} ({rel_path}) -- {exc}")

        sample_details.append(detail)

    all_passed = samples_passed == len(sample_ids)

    result = {
        "count_check_passed": True,  # we don't have expected_count here
        "expected_count": None,
        "actual_count": actual_count,
        "samples_checked": len(sample_ids),
        "samples_passed": samples_passed,
        "sample_details": sample_details,
        "all_passed": all_passed,
    }

    print(f"\n  Samples: {samples_passed}/{len(sample_ids)} passed.")
    return result


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI: run full pipeline + integration check on a GitHub repository."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s  %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Stage 6 -- Full pipeline: clone -> index -> validate.",
    )
    parser.add_argument(
        "github_url",
        help="Public GitHub repository URL.",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help="Clone destination directory.",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="ChromaDB collection name (auto-derived if omitted).",
    )
    parser.add_argument(
        "--chroma-dir",
        default="./chroma_db",
        help="ChromaDB persist directory (default: ./chroma_db).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size (default: 32).",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["python", "javascript", "typescript"],
        help="Languages to discover.",
    )
    args = parser.parse_args()

    # ---- Run full pipeline ----
    summary = run_full_pipeline(
        github_url=args.github_url,
        collection_name=args.collection,
        persist_directory=args.chroma_dir,
        dest_dir=args.dest,
        languages=args.languages,
        batch_size=args.batch_size,
    )

    if summary["total_chunks_stored"] == 0:
        print("[!]  No chunks stored. Skipping integration check.")
        raise SystemExit(0)

    # ---- Run integration check ----
    check = run_integration_check(
        collection_name=summary["collection_name"],
        persist_directory=args.chroma_dir,
        repo_local_path=summary["repo_local_path"],
    )

    # Update count check with pipeline data
    expected = summary["total_chunks_extracted"]
    actual = check["actual_count"]
    count_ok = actual == expected
    check["count_check_passed"] = count_ok
    check["expected_count"] = expected

    if count_ok:
        print(f"[OK]  Count check: {actual} stored == {expected} expected.")
    else:
        print(f"[FAIL] Count check: {actual} stored != {expected} expected.")

    # ---- Final verdict ----
    overall = check["all_passed"] and count_ok
    print(f"\n{'='*60}")
    if overall:
        print("RESULT: PASS -- All integration checks passed.")
    else:
        print("RESULT: FAIL -- One or more integration checks failed.")
        if not count_ok:
            print(f"  - Count mismatch: stored={actual}, expected={expected}")
        if not check["all_passed"]:
            for d in check["sample_details"]:
                if not d["match"]:
                    print(f"  - {d['name']}: {d['reason']}")
    print(f"{'='*60}")

    raise SystemExit(0 if overall else 1)


if __name__ == "__main__":
    main()
