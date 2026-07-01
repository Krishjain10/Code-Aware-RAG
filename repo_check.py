"""
repo_check.py -- Extension Stage 1: Repository pre-check utilities.

Provides a fast estimate of how many source files a repository contains,
used by the Chrome extension to show a confirmation dialog before indexing.

Reuses existing clone_repository and discover_source_files from repo_ingest.py
so the count matches exactly what real ingestion would process.
"""

from __future__ import annotations

import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Shared collection name derivation
# ---------------------------------------------------------------------------

def derive_collection_name(github_url: str) -> str:
    """Derive a ChromaDB collection name from a GitHub URL.

    This is the single source of truth for collection name derivation,
    used by both the ingestion pipeline and the check endpoint to ensure
    they always agree.

    Extracted from ``pipeline._sanitize_collection_name`` and the repo-name
    extraction logic in ``pipeline.run_full_pipeline``.

    Parameters:
        github_url: Full GitHub repository URL.

    Returns:
        A sanitized, lowercase collection name (3-63 chars).
    """
    repo_name = github_url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]

    name = repo_name.lower()
    name = re.sub(r"[^a-z0-9_\-]", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_-")
    if len(name) < 3:
        name = name + "_col"
    if len(name) > 63:
        name = name[:63].rstrip("_-")
    return name


# ---------------------------------------------------------------------------
# File count estimation
# ---------------------------------------------------------------------------

def estimate_repo_file_count(github_url: str) -> dict:
    """Clone (or reuse existing clone) and count discoverable source files.

    This function performs the same clone and file-discovery steps that
    the real ingestion pipeline does, so the count is accurate — not an
    overcount of every file in the repo.  The clone is reused if the user
    later confirms indexing.

    Parameters:
        github_url: Public GitHub repository URL.

    Returns:
        A dictionary: ``{ "file_count_estimate": int }``.

    Raises:
        RepoCloneError: If cloning fails (invalid URL, private repo, etc.).
    """
    from repo_ingest import clone_repository, discover_source_files

    # Derive destination path (same logic as pipeline.py)
    repo_name = github_url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    dest_dir = str(Path("cloned_repos") / repo_name)

    # Clone (or pull if already exists)
    local_path = clone_repository(github_url, dest_dir)

    # Discover files using the same filters as real ingestion
    files = discover_source_files(
        local_path,
        languages=["python", "javascript", "typescript"],
    )

    return {"file_count_estimate": len(files)}
