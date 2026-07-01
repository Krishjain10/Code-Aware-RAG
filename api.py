"""
api.py -- Stage 9 of the Code-Aware RAG system.

A thin FastAPI HTTP wrapper that exposes all previously built functionality:
  - Repository ingestion (pipeline.py)
  - Question answering (qa_engine.py)
  - Code suggestions (code_suggester.py)
  - Documentation generation (doc_generator.py)

All logic is imported from existing modules — this file contains no
embedding, parsing, retrieval, or prompt-construction code.

Extension Stage 1: Added CORS middleware and GET /repos/check endpoint.
"""

from __future__ import annotations

import logging
import threading
import traceback
from pathlib import Path
from typing import Any

import chromadb
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Code-Aware RAG API",
    description=(
        "HTTP API for the Code-Aware RAG system. Ingest repositories, "
        "ask questions, get code suggestions, and generate documentation."
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# CORS middleware  [Extension Stage 1]
# ---------------------------------------------------------------------------
# The Chrome extension's sidebar runs in the context of github.com pages
# but calls localhost:8000.  Browsers block this cross-origin request by
# default, so we explicitly allow GitHub's origin(s).

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://github.com",
        "https://www.github.com",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------------------------
# In-memory job tracker
# ---------------------------------------------------------------------------

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def _set_job(key: str, status: str, **extra: Any) -> None:
    """Thread-safe update of job status."""
    with _jobs_lock:
        if key not in _jobs:
            _jobs[key] = {}
        _jobs[key]["status"] = status
        _jobs[key].update(extra)


def _get_job(key: str) -> dict[str, Any] | None:
    """Thread-safe read of job status."""
    with _jobs_lock:
        return _jobs.get(key, None)


# ---------------------------------------------------------------------------
# Pydantic request/response models
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    """Request body for POST /repos/ingest."""
    github_url: str = Field(
        ..., description="Public GitHub repository URL.",
        json_schema_extra={"examples": ["https://github.com/pallets/flask"]},
    )


class IngestResponse(BaseModel):
    """Immediate response for POST /repos/ingest."""
    message: str
    collection_name: str
    status: str


class StatusResponse(BaseModel):
    """Response for GET /repos/{collection_name}/status."""
    collection_name: str
    status: str
    summary: dict | None = None
    error: str | None = None


class QARequest(BaseModel):
    """Request body for POST /qa/ask."""
    collection_name: str
    question: str
    top_k: int = Field(default=15, ge=1, le=50)
    llm_provider: str = Field(default="groq", pattern=r"^(groq|anthropic)$")
    chat_history: list[dict] | None = Field(
        default=None,
        description="Previous conversation messages, each with 'role' and 'content'.",
    )
    language: str | None = Field(default=None, description="Filter by programming language")
    chunk_type: str | None = Field(default=None, description="Filter by chunk type (e.g. 'function')")


class SuggestionRequest(BaseModel):
    """Request body for POST /suggestions/generate."""
    collection_name: str
    partial_code: str = ""
    description: str | None = None
    language: str
    top_k: int = Field(default=4, ge=1, le=20)
    llm_provider: str = Field(default="groq", pattern=r"^(groq|anthropic)$")


class DocGenerateRequest(BaseModel):
    """Request body for POST /docs/generate."""
    collection_name: str
    llm_provider: str = Field(default="groq", pattern=r"^(groq|anthropic)$")


class DocStatusResponse(BaseModel):
    """Response for GET /docs/{collection_name}/status."""
    collection_name: str
    status: str
    summary: dict | None = None
    markdown_content: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Global exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch unhandled exceptions and return clean JSON errors."""
    # Import known error classes lazily so the module loads even if
    # dependencies are missing at import time.
    from repo_ingest import RepoCloneError
    from ast_parser import UnsupportedLanguageError
    from llm_client import MissingAPIKeyError

    if isinstance(exc, MissingAPIKeyError):
        return JSONResponse(
            status_code=400,
            content={"error": "missing_api_key", "detail": str(exc)},
        )
    if isinstance(exc, RepoCloneError):
        return JSONResponse(
            status_code=400,
            content={"error": "clone_failed", "detail": str(exc)},
        )
    if isinstance(exc, UnsupportedLanguageError):
        return JSONResponse(
            status_code=400,
            content={"error": "unsupported_language", "detail": str(exc)},
        )
    if isinstance(exc, ValueError):
        return JSONResponse(
            status_code=400,
            content={"error": "invalid_input", "detail": str(exc)},
        )
    if isinstance(exc, HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "http_error", "detail": exc.detail},
        )

    # Unexpected errors -> 500
    logger.error("Unhandled exception: %s", traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "detail": f"An unexpected error occurred: {type(exc).__name__}: {exc}",
        },
    )


# ---------------------------------------------------------------------------
# Helper: check collection exists
# ---------------------------------------------------------------------------

def _collection_exists(collection_name: str, persist_directory: str = "./chroma_db") -> bool:
    """Check if a ChromaDB collection exists and contains at least one item.

    Uses the smallest possible ChromaDB call: get the collection reference
    and call ``.count()`` — no documents or embeddings are retrieved.
    """
    from db_client import get_chroma_client
    try:
        client = get_chroma_client(persist_directory)
        collection = client.get_collection(collection_name)
        return collection.count() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. POST /repos/ingest
# ---------------------------------------------------------------------------

def _run_ingest(github_url: str, collection_name: str) -> None:
    """Background worker for repository ingestion."""
    try:
        from pipeline import run_full_pipeline

        _set_job(f"ingest:{collection_name}", "in_progress")
        summary = run_full_pipeline(
            github_url=github_url,
            collection_name=collection_name,
        )
        _set_job(f"ingest:{collection_name}", "complete", summary=summary)
        logger.info("Ingestion complete for '%s'.", collection_name)
    except Exception as exc:
        logger.error("Ingestion failed for '%s': %s", collection_name, exc)
        _set_job(
            f"ingest:{collection_name}", "failed",
            error=f"{type(exc).__name__}: {exc}",
        )


@app.post(
    "/repos/ingest",
    response_model=IngestResponse,
    summary="Ingest a GitHub repository",
    description="Clone, parse, extract, embed, and store a repository. "
                "Runs as a background task.",
)
async def ingest_repo(body: IngestRequest) -> IngestResponse:
    """Start ingesting a GitHub repository."""
    from repo_check import derive_collection_name

    # Derive collection name using the shared function (same as pipeline)
    collection_name = derive_collection_name(body.github_url)

    # Check if already in progress
    job = _get_job(f"ingest:{collection_name}")
    if job and job["status"] == "in_progress":
        return IngestResponse(
            message="Ingestion is already in progress for this repository.",
            collection_name=collection_name,
            status="in_progress",
        )

    # Launch background thread
    _set_job(f"ingest:{collection_name}", "in_progress")
    thread = threading.Thread(
        target=_run_ingest,
        args=(body.github_url, collection_name),
        daemon=True,
    )
    thread.start()

    return IngestResponse(
        message="Ingestion started. Poll GET /repos/{collection_name}/status for progress.",
        collection_name=collection_name,
        status="in_progress",
    )


# ---------------------------------------------------------------------------
# 2. GET /repos/{collection_name}/status
# ---------------------------------------------------------------------------

@app.get(
    "/repos/{collection_name}/status",
    response_model=StatusResponse,
    summary="Check ingestion status",
)
async def get_ingest_status(collection_name: str) -> StatusResponse:
    """Check the ingestion status for a collection."""
    job = _get_job(f"ingest:{collection_name}")

    if job is None:
        # Check if collection exists anyway (indexed before this server started)
        if _collection_exists(collection_name):
            return StatusResponse(
                collection_name=collection_name,
                status="complete",
                summary={"note": "Collection exists (indexed in a prior session)."},
            )
        raise HTTPException(
            status_code=404,
            detail=f"No ingestion found for collection '{collection_name}'.",
        )

    return StatusResponse(
        collection_name=collection_name,
        status=job["status"],
        summary=job.get("summary"),
        error=job.get("error"),
    )


# ---------------------------------------------------------------------------
# 3. POST /qa/ask
# ---------------------------------------------------------------------------

@app.post(
    "/qa/ask",
    summary="Ask a question about an indexed codebase",
    description="Retrieve relevant code chunks and generate a grounded answer.",
)
async def ask_question(body: QARequest) -> dict:
    """Ask a question about an indexed codebase."""
    if not _collection_exists(body.collection_name):
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{body.collection_name}' does not exist. "
                   f"Ingest a repository first via POST /repos/ingest.",
        )

    from qa_engine import generate_answer

    result = generate_answer(
        question=body.question,
        collection_name=body.collection_name,
        top_k=body.top_k,
        llm_provider=body.llm_provider,
        chat_history=body.chat_history,
        language=body.language,
        chunk_type=body.chunk_type,
    )
    return result

@app.post(
    "/qa/ask/stream",
    summary="Ask a question about an indexed codebase (streaming)",
    description="Retrieve relevant code chunks and stream the grounded answer.",
)
async def ask_question_stream(body: QARequest):
    """Ask a question about an indexed codebase, returning SSE."""
    if not _collection_exists(body.collection_name):
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{body.collection_name}' does not exist. "
                   f"Ingest a repository first via POST /repos/ingest.",
        )

    from qa_engine import generate_answer_stream
    from fastapi.responses import StreamingResponse
    import json

    def event_generator():
        try:
            for event in generate_answer_stream(
                question=body.question,
                collection_name=body.collection_name,
                top_k=body.top_k,
                llm_provider=body.llm_provider,
                chat_history=body.chat_history,
                language=body.language,
                chunk_type=body.chunk_type,
            ):
                # Format as Server-Sent Event (SSE)
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.error("Error during streaming: %s", str(e))
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        finally:
            yield "data: {\"type\": \"done\"}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# 4. POST /suggestions/generate
# ---------------------------------------------------------------------------

@app.post(
    "/suggestions/generate",
    summary="Generate a code suggestion",
    description="Retrieve similar existing code and generate a suggestion "
                "consistent with the codebase's patterns.",
)
async def generate_code_suggestion(body: SuggestionRequest) -> dict:
    """Generate a code suggestion grounded in codebase patterns."""
    # Input validation first (before collection check)
    if not body.partial_code.strip() and not body.description:
        raise HTTPException(
            status_code=400,
            detail="At least one of 'partial_code' or 'description' must be provided.",
        )

    if not _collection_exists(body.collection_name):
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{body.collection_name}' does not exist. "
                   f"Ingest a repository first via POST /repos/ingest.",
        )

    from code_suggester import generate_suggestion

    result = generate_suggestion(
        partial_code=body.partial_code,
        description=body.description,
        collection_name=body.collection_name,
        language=body.language,
        top_k=body.top_k,
        llm_provider=body.llm_provider,
    )
    return result


# ---------------------------------------------------------------------------
# 5. POST /docs/generate
# ---------------------------------------------------------------------------

def _run_doc_generation(collection_name: str, llm_provider: str) -> None:
    """Background worker for documentation generation."""
    try:
        from doc_generator import generate_repo_documentation, _load_chunks_from_chromadb

        _set_job(f"docs:{collection_name}", "in_progress")

        chunks = _load_chunks_from_chromadb(collection_name)
        if not chunks:
            _set_job(
                f"docs:{collection_name}", "failed",
                error="No chunks found in the collection.",
            )
            return

        output_path = f"./GENERATED_DOCS_{collection_name}.md"
        report = generate_repo_documentation(
            chunks,
            output_path=output_path,
            llm_provider=llm_provider,
        )

        # Read the generated markdown
        md_content = Path(output_path).read_text(encoding="utf-8")

        _set_job(
            f"docs:{collection_name}", "complete",
            summary=report,
            markdown_content=md_content,
        )
        logger.info("Documentation generation complete for '%s'.", collection_name)
    except Exception as exc:
        logger.error("Doc generation failed for '%s': %s", collection_name, exc)
        _set_job(
            f"docs:{collection_name}", "failed",
            error=f"{type(exc).__name__}: {exc}",
        )


@app.post(
    "/docs/generate",
    summary="Generate repository documentation",
    description="Generate docstrings and file summaries for all chunks. "
                "Runs as a background task.",
)
async def generate_docs(body: DocGenerateRequest) -> dict:
    """Start generating documentation for a collection."""
    if not _collection_exists(body.collection_name):
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{body.collection_name}' does not exist. "
                   f"Ingest a repository first via POST /repos/ingest.",
        )

    # Check if already in progress
    job = _get_job(f"docs:{body.collection_name}")
    if job and job["status"] == "in_progress":
        return {
            "message": "Documentation generation is already in progress.",
            "collection_name": body.collection_name,
            "status": "in_progress",
        }

    # Launch background thread
    _set_job(f"docs:{body.collection_name}", "in_progress")
    thread = threading.Thread(
        target=_run_doc_generation,
        args=(body.collection_name, body.llm_provider),
        daemon=True,
    )
    thread.start()

    return {
        "message": "Documentation generation started. "
                   "Poll GET /docs/{collection_name}/status for progress.",
        "collection_name": body.collection_name,
        "status": "in_progress",
    }


# ---------------------------------------------------------------------------
# 6. GET /docs/{collection_name}/status
# ---------------------------------------------------------------------------

@app.get(
    "/docs/{collection_name}/status",
    response_model=DocStatusResponse,
    summary="Check documentation generation status",
)
async def get_doc_status(collection_name: str) -> DocStatusResponse:
    """Check the documentation generation status for a collection."""
    job = _get_job(f"docs:{collection_name}")

    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"No documentation generation found for '{collection_name}'.",
        )

    return DocStatusResponse(
        collection_name=collection_name,
        status=job["status"],
        summary=job.get("summary"),
        markdown_content=job.get("markdown_content"),
        error=job.get("error"),
    )


# ---------------------------------------------------------------------------
# GET /repos/check  [Extension Stage 1]
# ---------------------------------------------------------------------------
# Pre-indexing check: is a repo already indexed? If not, how many files
# would it need to process?  Never triggers ingestion.

class RepoCheckResponse(BaseModel):
    """Response for GET /repos/check."""
    indexed: bool
    file_count_estimate: int | None = None
    collection_name: str


@app.get(
    "/repos/check",
    response_model=RepoCheckResponse,
    summary="Check if a repo is indexed and estimate file count",
    description="Returns whether the repo is already indexed. If not, "
                "clones the repo and counts discoverable source files so "
                "the extension can show a confirmation dialog. Never "
                "triggers indexing.",
)
async def check_repo(
    github_url: str = Query(..., description="Public GitHub repository URL."),
) -> RepoCheckResponse:
    """Check repo indexing status and estimate file count if needed."""
    from repo_check import derive_collection_name, estimate_repo_file_count

    collection_name = derive_collection_name(github_url)

    # Check if already indexed (lightweight ChromaDB check)
    if _collection_exists(collection_name):
        return RepoCheckResponse(
            indexed=True,
            file_count_estimate=None,
            collection_name=collection_name,
        )

    # Not indexed — estimate file count
    result = estimate_repo_file_count(github_url)
    return RepoCheckResponse(
        indexed=False,
        file_count_estimate=result["file_count_estimate"],
        collection_name=collection_name,
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", summary="Health check")
async def health() -> dict:
    """Simple health check endpoint."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    # Bind to localhost (127.0.0.1) instead of 0.0.0.0 for security
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
