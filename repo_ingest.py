"""
repo_ingest.py — Stage 1 of the Code-Aware RAG system.

Responsible for:
  1. Cloning a public GitHub repository (or pulling latest if already cloned).
  2. Discovering source files for specified languages.
  3. Producing a summary of the discovered files.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

import git  # GitPython

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class RepoCloneError(Exception):
    """Raised when cloning or pulling a repository fails.

    Attributes:
        message: Human-readable description of the failure.
    """


# ---------------------------------------------------------------------------
# URL validation
# ---------------------------------------------------------------------------

def validate_github_url(url: str) -> None:
    """Validate that *url* is a well-formed public GitHub repository URL.

    Accepted format:
        ``https://github.com/{owner}/{repo}``
        ``https://github.com/{owner}/{repo}.git``

    Rejects:
        - Non-HTTPS schemes (``http://``, ``git://``, ``ssh://``)
        - Non-GitHub hostnames
        - URLs with embedded credentials (``user:pass@``)
        - Paths that don't match ``/{owner}/{repo}``
        - URLs with query parameters or fragments

    Parameters:
        url: The URL to validate.

    Raises:
        ValueError: If the URL is not a valid GitHub repository URL.
    """
    parsed = urlparse(url)

    # Scheme must be HTTPS
    if parsed.scheme != "https":
        raise ValueError(
            f"Only HTTPS GitHub URLs are accepted (got scheme '{parsed.scheme}'). "
            f"Use: https://github.com/owner/repo"
        )

    # Hostname must be github.com
    hostname = parsed.hostname or ""
    if hostname not in ("github.com", "www.github.com"):
        raise ValueError(
            f"Only github.com URLs are accepted (got hostname '{hostname}'). "
            f"This tool does not support cloning from arbitrary git hosts."
        )

    # No embedded credentials
    if parsed.username or parsed.password:
        raise ValueError(
            "URLs with embedded credentials are not accepted. "
            "Use: https://github.com/owner/repo"
        )

    # No query params or fragments
    if parsed.query:
        raise ValueError(
            "URLs with query parameters are not accepted. "
            "Use: https://github.com/owner/repo"
        )
    if parsed.fragment:
        raise ValueError(
            "URLs with fragments are not accepted. "
            "Use: https://github.com/owner/repo"
        )

    # Path must be /{owner}/{repo} (exactly 2 segments, ignoring .git suffix)
    segments = [s for s in parsed.path.split("/") if s]
    if len(segments) != 2:
        raise ValueError(
            f"URL path must contain exactly owner/repo (got '{parsed.path}'). "
            f"Use: https://github.com/owner/repo"
        )

    owner, repo = segments[0], segments[1]
    # Strip .git suffix if present
    if repo.endswith(".git"):
        repo = repo[:-4]

    # Validate characters
    import re
    valid_name = re.compile(r"^[a-zA-Z0-9._-]+$")
    if not valid_name.match(owner):
        raise ValueError(
            f"Invalid GitHub owner name: '{owner}'. "
            "Owner names can only contain alphanumeric characters, hyphens, underscores, and dots."
        )
    if not valid_name.match(repo):
        raise ValueError(
            f"Invalid GitHub repo name: '{repo}'. "
            "Repo names can only contain alphanumeric characters, hyphens, underscores, and dots."
        )


# ---------------------------------------------------------------------------
# Language → extension mapping
# ---------------------------------------------------------------------------

_LANGUAGE_EXTENSIONS: dict[str, list[str]] = {
    "python": [".py"],
    "javascript": [".js", ".jsx", ".mjs"],
    "typescript": [".ts", ".tsx"],
}

# Directories to skip during file discovery (case-sensitive names).
_EXCLUDED_DIRS: set[str] = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    "vendor",
    ".pytest_cache",
    "site-packages",
}

# Files larger than this are silently skipped.
_MAX_FILE_SIZE_BYTES: int = 1_000_000  # 1 MB


# ---------------------------------------------------------------------------
# 1. clone_repository
# ---------------------------------------------------------------------------

def clone_repository(github_url: str, dest_dir: str) -> str:
    """Clone a public GitHub repository, or pull latest changes if it already exists.

    Parameters:
        github_url: HTTPS URL of the GitHub repository.
        dest_dir:   Local directory path where the repository should be cloned.

    Returns:
        The absolute path (as a string) to the cloned repository on disk.

    Raises:
        ValueError: If the URL is not a valid GitHub HTTPS URL.
        RepoCloneError: If the URL is invalid, the repo is private /
                        inaccessible, or cloning / pulling fails for any reason.
    """
    # Security: validate URL before any git operation
    validate_github_url(github_url)

    dest_path = Path(dest_dir).resolve()

    # ------------------------------------------------------------------
    # Case A — destination already exists and contains a valid git repo.
    # ------------------------------------------------------------------
    if dest_path.exists():
        try:
            repo = git.Repo(dest_path)
            if repo.bare:
                raise RepoCloneError(
                    f"Directory '{dest_path}' contains a bare git repository. "
                    "Expected a normal (non-bare) clone."
                )
            # Pull latest changes on the active branch.
            origin = repo.remotes.origin
            origin.pull()
            return str(dest_path)
        except git.InvalidGitRepositoryError:
            raise RepoCloneError(
                f"Directory '{dest_path}' already exists but is not a valid "
                "git repository. Remove it manually or choose a different "
                "destination."
            )
        except git.GitCommandError as exc:
            raise RepoCloneError(
                f"Failed to pull latest changes in '{dest_path}': {exc}"
            ) from exc
        except Exception as exc:
            # Catch-all so raw GitPython errors never propagate.
            if isinstance(exc, RepoCloneError):
                raise
            raise RepoCloneError(
                f"Unexpected error while updating '{dest_path}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Case B — fresh clone.
    # ------------------------------------------------------------------
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        git.Repo.clone_from(github_url, str(dest_path))
        return str(dest_path)
    except git.GitCommandError as exc:
        raise RepoCloneError(
            f"Failed to clone '{github_url}' into '{dest_path}': {exc}"
        ) from exc
    except Exception as exc:
        if isinstance(exc, RepoCloneError):
            raise
        raise RepoCloneError(
            f"Unexpected error while cloning '{github_url}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# 2. discover_source_files
# ---------------------------------------------------------------------------

def discover_source_files(
    repo_path: str,
    languages: list[str] | None = None,
) -> list[dict]:
    """Walk a repository and return metadata for every matching source file.

    Parameters:
        repo_path: Absolute or relative path to the root of the cloned repo.
        languages: Languages to include.  Defaults to
                   ``["python", "javascript", "typescript"]``.
                   Each entry must be a key in the internal extension map.

    Returns:
        A list of dictionaries sorted alphabetically by ``relative_path``.
        Each dictionary has the keys:

        - ``absolute_path``  (*str*) — full path on disk.
        - ``relative_path``  (*str*) — path relative to *repo_path*.
        - ``language``       (*str*) — one of the requested languages.
        - ``size_bytes``     (*int*) — file size in bytes.

    Notes:
        * Directories listed in ``_EXCLUDED_DIRS`` are skipped entirely.
        * Files exceeding 1 MB are silently skipped.
    """
    if languages is None:
        languages = ["python", "javascript", "typescript"]

    # Build a reverse map: extension → language (only for requested languages).
    ext_to_lang: dict[str, str] = {}
    for lang in languages:
        for ext in _LANGUAGE_EXTENSIONS.get(lang, []):
            ext_to_lang[ext] = lang

    root = Path(repo_path).resolve()
    results: list[dict] = []

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune excluded directories *in-place* so os.walk won't descend.
        dirnames[:] = [
            d for d in dirnames if d not in _EXCLUDED_DIRS
        ]

        for filename in filenames:
            ext = Path(filename).suffix.lower()
            if ext not in ext_to_lang:
                continue

            filepath = Path(dirpath) / filename
            try:
                size = filepath.stat().st_size
            except OSError:
                continue  # unreadable / broken symlink — skip silently.

            if size > _MAX_FILE_SIZE_BYTES:
                continue

            results.append(
                {
                    "absolute_path": str(filepath),
                    "relative_path": str(filepath.relative_to(root)),
                    "language": ext_to_lang[ext],
                    "size_bytes": size,
                }
            )

    results.sort(key=lambda f: f["relative_path"])
    return results


# ---------------------------------------------------------------------------
# 3. get_repo_summary
# ---------------------------------------------------------------------------

def get_repo_summary(file_list: list[dict]) -> dict:
    """Produce a high-level summary from the output of :func:`discover_source_files`.

    Parameters:
        file_list: The list of file-info dictionaries returned by
                   ``discover_source_files``.

    Returns:
        A dictionary with the keys:

        - ``total_files``       (*int*)  — number of files.
        - ``files_by_language`` (*dict*) — ``{language: count}`` mapping.
        - ``total_size_bytes``  (*int*)  — combined size of all files.
    """
    files_by_language: dict[str, int] = {}
    total_size: int = 0

    for entry in file_list:
        lang = entry["language"]
        files_by_language[lang] = files_by_language.get(lang, 0) + 1
        total_size += entry["size_bytes"]

    return {
        "total_files": len(file_list),
        "files_by_language": files_by_language,
        "total_size_bytes": total_size,
    }


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _format_size(size_bytes: int) -> str:
    """Return a human-friendly size string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def main() -> None:
    """CLI entry-point: clone a repo, discover files, print summary."""
    parser = argparse.ArgumentParser(
        description="Stage 1 — Clone a GitHub repository and discover source files.",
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
    args = parser.parse_args()

    # Derive a destination from the URL if not provided.
    repo_name = args.github_url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    dest_dir = args.dest or str(Path("cloned_repos") / repo_name)

    # 1. Clone / pull
    print(f"[..]  Cloning {args.github_url} -> {dest_dir} ...")
    try:
        local_path = clone_repository(args.github_url, dest_dir)
    except RepoCloneError as exc:
        print(f"[ERR] {exc}")
        raise SystemExit(1)
    print(f"[OK]  Repository ready at: {local_path}\n")

    # 2. Discover files
    files = discover_source_files(local_path, languages=args.languages)

    # 3. Summary
    summary = get_repo_summary(files)
    print("-- Repository Summary ----------------------------------")
    print(f"  Total files  : {summary['total_files']}")
    print(f"  Total size   : {_format_size(summary['total_size_bytes'])}")
    for lang, count in sorted(summary["files_by_language"].items()):
        print(f"  {lang:>14}: {count} files")
    print("--------------------------------------------------------\n")

    # 4. First 10 files
    preview = files[:10]
    if preview:
        print(f"[>>]  First {len(preview)} discovered files:")
        for i, f in enumerate(preview, 1):
            print(
                f"  {i:>3}. [{f['language']:>12}]  "
                f"{f['relative_path']}  ({_format_size(f['size_bytes'])})"
            )
    else:
        print("[!]  No source files found for the requested languages.")


if __name__ == "__main__":
    main()
