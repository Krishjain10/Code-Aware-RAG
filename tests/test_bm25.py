import os
import tempfile
import pytest
from bm25_utils import tokenize, build_and_save_bm25_index, get_bm25_scores

def test_tokenize():
    text = "def my_function():\n    return 'Hello World'"
    tokens = tokenize(text)
    assert "def" in tokens
    assert "my_function" in tokens
    assert "return" in tokens
    assert "hello" in tokens
    assert "world" in tokens

def test_bm25_build_and_score():
    with tempfile.TemporaryDirectory() as tmpdir:
        chunks = [
            {"chunk_id": "c1", "source_code": "def hello(): print('hello')", "language": "python", "chunk_type": "function"},
            {"chunk_id": "c2", "source_code": "def goodbye(): print('goodbye')", "language": "python", "chunk_type": "function"},
            {"chunk_id": "c3", "source_code": "const hello = () => console.log('hello')", "language": "javascript", "chunk_type": "function"},
        ]
        
        build_and_save_bm25_index(chunks, "test_repo", tmpdir)
        
        # Test basic scoring
        scores = get_bm25_scores("hello", "test_repo", tmpdir)
        assert len(scores) == 3
        assert scores["c1"] > 0
        assert scores["c3"] > 0
        assert scores["c2"] == 0
        
        # Test metadata filtering (language)
        scores_py = get_bm25_scores("hello", "test_repo", tmpdir, language="python")
        assert scores_py["c1"] > 0
        assert "c3" not in scores_py # filtered out
        
        # Test metadata filtering (chunk_type)
        scores_type = get_bm25_scores("goodbye", "test_repo", tmpdir, chunk_type="class")
        assert "c2" not in scores_type # filtered out
