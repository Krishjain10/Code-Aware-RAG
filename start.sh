#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────
# start.sh — Start the Code-Aware RAG backend (macOS / Linux)
#
# Usage:
#   chmod +x start.sh   # one-time setup
#   ./start.sh           # run each session
#
# The server runs in the foreground. Press Ctrl+C to stop it.
# ──────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Navigate to project directory (same dir as this script) ──────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Virtual environment activation ───────────────────────────────────
if [ -d "./venv" ]; then
    echo "[OK]  Activating virtual environment (./venv) ..."
    source "./venv/bin/activate"
elif [ -d "./.venv" ]; then
    echo "[OK]  Activating virtual environment (./.venv) ..."
    source "./.venv/bin/activate"
else
    echo "[WARNING]  No virtual environment found at ./venv or ./.venv."
    echo "           Using system Python: $(which python3 || which python)"
    echo "           If dependencies are missing, create a venv first."
    echo ""
fi

# ── Environment variable checks ──────────────────────────────────────
MISSING=0

if [ -z "${GROQ_API_KEY:-}" ]; then
    echo "[MISSING]  GROQ_API_KEY is not set."
    echo "           This is required for the default LLM provider (Groq)."
    echo "           Fix:  export GROQ_API_KEY=gsk_your_key_here"
    echo ""
    MISSING=1
fi

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo "[MISSING]  ANTHROPIC_API_KEY is not set."
    echo "           This is required if you use the Anthropic provider."
    echo "           Fix:  export ANTHROPIC_API_KEY=sk-ant-your_key_here"
    echo ""
    # Only count as fatal if GROQ is also missing
    if [ "$MISSING" -eq 1 ]; then
        MISSING=2
    fi
fi

if [ "$MISSING" -eq 2 ]; then
    echo "──────────────────────────────────────────────────────────────"
    echo "[ERROR]  Neither GROQ_API_KEY nor ANTHROPIC_API_KEY is set."
    echo "         At least one LLM API key is required for the backend"
    echo "         to handle Q&A, suggestions, and documentation requests."
    echo ""
    echo "         Set one (or both) and try again:"
    echo "           export GROQ_API_KEY=gsk_..."
    echo "           export ANTHROPIC_API_KEY=sk-ant-..."
    echo "──────────────────────────────────────────────────────────────"
    exit 1
fi

# ── Start the server ─────────────────────────────────────────────────
echo "──────────────────────────────────────────────────────────────"
echo "  Code-RAG backend starting ..."
echo "  http://127.0.0.1:8000"
echo "  Press Ctrl+C to stop."
echo "──────────────────────────────────────────────────────────────"
echo ""

exec uvicorn api:app \
    --host 127.0.0.1 \
    --port 8000 \
    --reload
