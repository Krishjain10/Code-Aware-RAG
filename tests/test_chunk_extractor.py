"""
test_chunk_extractor.py -- Test-first suite for Stage 3 (chunk extraction).

Written BEFORE the IIFE recursive-descent fix so that:
  - Existing passing cases document correct behaviour and catch regressions.
  - The IIFE test documents the known broken case and becomes the success
    criterion for the fix.

Run:
    pytest tests/test_chunk_extractor.py -v
"""

from __future__ import annotations

import pytest

from ast_parser import parse_file
from chunk_extractor import extract_chunks, CodeChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_file_info(source: str, language: str, filename: str = "test_file") -> dict:
    """Build a fake file_info dict and parse it, returning the parsed result."""
    import tempfile, os
    ext = {"python": ".py", "javascript": ".js", "typescript": ".ts"}[language]
    full_name = filename + ext

    with tempfile.NamedTemporaryFile(
        mode="wb", suffix=ext, delete=False
    ) as f:
        f.write(source.encode("utf-8"))
        tmp_path = f.name

    try:
        file_info = {
            "absolute_path": tmp_path,
            "relative_path": full_name,
            "language": language,
            "size_bytes": len(source.encode("utf-8")),
        }
        parsed = parse_file(file_info)
        return parsed
    finally:
        os.unlink(tmp_path)


def _extract(source: str, language: str) -> list[CodeChunk]:
    """Parse source code and extract chunks. Convenience wrapper for tests."""
    parsed = _make_file_info(source, language)
    assert parsed["parse_success"], f"Parse failed for {language} source"
    return extract_chunks(parsed)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestTopLevelFunctionPython:
    """Top-level Python function definitions should produce exactly 1 chunk."""

    def test_simple_function(self):
        source = 'def foo():\n    return 42\n'
        chunks = _extract(source, "python")
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "function"
        assert chunks[0].name == "foo"

    def test_function_with_docstring(self):
        source = 'def bar(x, y):\n    """Add two numbers."""\n    return x + y\n'
        chunks = _extract(source, "python")
        assert len(chunks) == 1
        assert chunks[0].name == "bar"
        assert chunks[0].docstring_or_comment is not None
        assert "Add two numbers" in chunks[0].docstring_or_comment


class TestTopLevelClassPython:
    """A Python class should produce 1 class chunk + 1 method chunk per method."""

    def test_class_with_methods(self):
        source = (
            "class Foo:\n"
            "    def bar(self):\n"
            "        pass\n"
            "    def baz(self):\n"
            "        pass\n"
        )
        chunks = _extract(source, "python")
        assert len(chunks) == 3  # 1 class + 2 methods
        types = {c.chunk_type for c in chunks}
        assert "class" in types
        assert "method" in types
        method_chunks = [c for c in chunks if c.chunk_type == "method"]
        assert len(method_chunks) == 2
        method_names = {c.name for c in method_chunks}
        assert method_names == {"bar", "baz"}


class TestArrowFunctionJS:
    """Arrow functions assigned to const/let/var should be extracted."""

    def test_const_arrow(self):
        source = "const greet = (name) => {\n  return `Hello ${name}`;\n};\n"
        chunks = _extract(source, "javascript")
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "function"
        assert chunks[0].name == "greet"


class TestExportFunctionJS:
    """Exported function declarations should be extracted."""

    def test_export_function(self):
        source = "export function handleRequest(req, res) {\n  res.send('ok');\n}\n"
        chunks = _extract(source, "javascript")
        assert len(chunks) == 1
        assert chunks[0].name == "handleRequest"


class TestDecoratedFunctionPython:
    """Decorated Python functions should include the decorator in source."""

    def test_decorated_function(self):
        source = "@app.route('/hello')\ndef hello():\n    return 'world'\n"
        chunks = _extract(source, "python")
        assert len(chunks) == 1
        assert chunks[0].name == "hello"
        # The decorator should be included in the source code
        assert "@app.route" in chunks[0].source_code


class TestIIFEFunctionsJS:
    """Functions inside IIFEs should be extracted.

    This test documents the KNOWN BUG: the current implementation produces
    0 chunks for IIFE-wrapped code. After the fix, this test should pass.
    """

    def test_iife_arrow(self):
        """(() => { function foo() {} function bar() {} })()"""
        source = (
            "(() => {\n"
            "  'use strict';\n"
            "\n"
            "  function getConversationId() {\n"
            "    return window.location.pathname.split('/').pop();\n"
            "  }\n"
            "\n"
            "  function observeUrlChanges(callback) {\n"
            "    let lastUrl = location.href;\n"
            "    setInterval(() => {\n"
            "      if (location.href !== lastUrl) {\n"
            "        lastUrl = location.href;\n"
            "        callback();\n"
            "      }\n"
            "    }, 1000);\n"
            "  }\n"
            "})();\n"
        )
        chunks = _extract(source, "javascript")
        # After fix: should find 2 function declarations inside the IIFE
        assert len(chunks) >= 2
        names = {c.name for c in chunks}
        assert "getConversationId" in names
        assert "observeUrlChanges" in names

    def test_iife_regular_function(self):
        """(function() { function inner() {} })()"""
        source = (
            "(function() {\n"
            "  function processData(data) {\n"
            "    return data.map(x => x * 2);\n"
            "  }\n"
            "})();\n"
        )
        chunks = _extract(source, "javascript")
        assert len(chunks) >= 1
        assert any(c.name == "processData" for c in chunks)


class TestMultipleFunctionsPython:
    """Multiple top-level functions should all be extracted."""

    def test_multiple_functions(self):
        source = (
            "def alpha():\n"
            "    pass\n"
            "\n"
            "def beta(x):\n"
            "    return x\n"
            "\n"
            "def gamma(a, b):\n"
            "    return a + b\n"
        )
        chunks = _extract(source, "python")
        assert len(chunks) == 3
        names = {c.name for c in chunks}
        assert names == {"alpha", "beta", "gamma"}


class TestChunkMetadata:
    """Verify chunk metadata fields are populated correctly."""

    def test_line_numbers(self):
        source = "# comment\ndef foo():\n    pass\n"
        chunks = _extract(source, "python")
        assert len(chunks) == 1
        assert chunks[0].start_line == 2  # function starts on line 2
        assert chunks[0].end_line == 3

    def test_language_field(self):
        source = "function bar() { return 1; }\n"
        chunks = _extract(source, "javascript")
        assert len(chunks) == 1
        assert chunks[0].language == "javascript"

    def test_chunk_id_is_deterministic(self):
        source = "def baz():\n    pass\n"
        chunks1 = _extract(source, "python")
        chunks2 = _extract(source, "python")
        assert chunks1[0].chunk_id == chunks2[0].chunk_id

    def test_chunk_id_is_sha256_hex(self):
        source = "def qux():\n    pass\n"
        chunks = _extract(source, "python")
        assert len(chunks[0].chunk_id) == 64  # SHA-256 hex digest
        assert all(c in "0123456789abcdef" for c in chunks[0].chunk_id)

class TestInlineCallbackGuard:
    """Verify that inline callbacks (e.g. inside setTimeout) are NOT extracted
    as top-level chunks by the recursive descent logic.
    """

    def test_inline_callback_not_extracted(self):
        source = (
            "function setupTimer() {\n"
            "  setTimeout(function callback() {\n"
            "    console.log('tick');\n"
            "  }, 1000);\n"
            "}\n"
        )
        chunks = _extract(source, "javascript")
        # We should only get the setupTimer function, NOT the callback function.
        assert len(chunks) == 1
        assert chunks[0].name == "setupTimer"
        assert "console.log('tick');" in chunks[0].source_code
