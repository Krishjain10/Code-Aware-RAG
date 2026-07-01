"""
db_client.py -- Singleton manager for ChromaDB PersistentClient.

This prevents SQLite database locking issues in concurrent environments 
(e.g. FastAPI server) by ensuring only one PersistentClient instance 
is created per process for a given directory.
"""

from __future__ import annotations

import logging
import os

import chromadb

logger = logging.getLogger(__name__)

# Dictionary to store singleton clients keyed by absolute path
_clients: dict[str, chromadb.PersistentClient] = {}

def get_chroma_client(persist_directory: str) -> chromadb.PersistentClient:
    """Return a singleton ChromaDB PersistentClient for the given directory.

    If a client for the exact directory path has already been created in this process,
    the existing instance is returned. Otherwise, a new client is instantiated, cached,
    and returned.

    Parameters:
        persist_directory: Path to the ChromaDB directory.

    Returns:
        A chromadb.PersistentClient instance.
    """
    abs_path = os.path.abspath(persist_directory)
    if abs_path not in _clients:
        logger.debug("Creating new ChromaDB PersistentClient for %s", abs_path)
        _clients[abs_path] = chromadb.PersistentClient(path=abs_path)
    else:
        logger.debug("Reusing existing ChromaDB PersistentClient for %s", abs_path)
    return _clients[abs_path]
