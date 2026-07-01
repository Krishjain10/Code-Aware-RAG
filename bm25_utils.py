"""
bm25_utils.py -- BM25 indexing and querying utilities for Hybrid Search.
"""

import os
import re
import pickle
import logging
from typing import Any

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

def tokenize(text: str) -> list[str]:
    """Tokenize source code or queries for BM25.
    
    Splits on non-alphanumeric characters, producing lowercase terms.
    This handles camelCase to some extent (it doesn't split camel case, 
    but for BM25, exact sub-token matching is usually fine if we split on punctuation).
    """
    return [t.lower() for t in re.split(r'\W+', text) if t]


def build_and_save_bm25_index(
    chunks: list[dict],
    collection_name: str,
    persist_directory: str
) -> None:
    """Build a BM25 index from a list of chunks and save it to disk.
    
    Parameters:
        chunks: List of chunk dictionaries containing 'source_code' and 'chunk_id'.
        collection_name: Name of the collection.
        persist_directory: Path to the ChromaDB persist directory.
    """
    if not chunks:
        return
        
    docs = []
    ids = []
    metadatas = []
    for c in chunks:
        # Support both CodeChunk objects and dicts
        source = c.source_code if hasattr(c, "source_code") else c["source_code"]
        c_id = c.chunk_id if hasattr(c, "chunk_id") else c["chunk_id"]
        lang = c.language if hasattr(c, "language") else c.get("language", "")
        ctype = c.chunk_type if hasattr(c, "chunk_type") else c.get("chunk_type", "")
        
        docs.append(tokenize(source))
        ids.append(c_id)
        metadatas.append({"language": lang, "chunk_type": ctype})
        
    bm25 = BM25Okapi(docs)
    
    os.makedirs(persist_directory, exist_ok=True)
    file_path = os.path.join(persist_directory, f"{collection_name}_bm25.pkl")
    
    with open(file_path, "wb") as f:
        pickle.dump({"model": bm25, "ids": ids, "metadatas": metadatas}, f)
        
    logger.info("Saved BM25 index for %d chunks to %s", len(docs), file_path)


def load_bm25_index(collection_name: str, persist_directory: str) -> dict[str, Any] | None:
    """Load the BM25 index from disk, if it exists."""
    file_path = os.path.join(persist_directory, f"{collection_name}_bm25.pkl")
    if not os.path.exists(file_path):
        return None
        
    with open(file_path, "rb") as f:
        return pickle.load(f)


def get_bm25_scores(
    query: str, 
    collection_name: str, 
    persist_directory: str,
    language: str | None = None,
    chunk_type: str | None = None,
) -> dict[str, float]:
    """Get BM25 scores for a query, optionally filtering by metadata.
    
    Returns:
        A dictionary mapping chunk_id to its BM25 score.
    """
    index_data = load_bm25_index(collection_name, persist_directory)
    if not index_data:
        return {}
        
    bm25: BM25Okapi = index_data["model"]
    ids: list[str] = index_data["ids"]
    metadatas: list[dict] = index_data.get("metadatas", [])
    
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    
    result = {}
    for i, (chunk_id, score) in enumerate(zip(ids, scores)):
        # Apply filters if we have metadata
        if metadatas and i < len(metadatas):
            meta = metadatas[i]
            if language and meta.get("language") != language:
                continue
            if chunk_type and meta.get("chunk_type") != chunk_type:
                continue
        result[chunk_id] = score
        
    return result
