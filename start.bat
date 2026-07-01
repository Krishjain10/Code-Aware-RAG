@echo off
setlocal EnableDelayedExpansion
REM ──────────────────────────────────────────────────────────────────
REM start.bat — Start the Code-Aware RAG backend (Windows)
REM
REM Usage:
REM   start.bat          (from the project directory)
REM
REM The server runs in the foreground. Press Ctrl+C to stop it.
REM ──────────────────────────────────────────────────────────────────

REM ── Navigate to project directory (same dir as this script) ──────
cd /d "%~dp0"

REM ── Virtual environment activation ───────────────────────────────
if exist "venv\Scripts\activate.bat" (
    echo [OK]  Activating virtual environment .\venv ...
    call "venv\Scripts\activate.bat"
) else if exist ".venv\Scripts\activate.bat" (
    echo [OK]  Activating virtual environment .\.venv ...
    call ".venv\Scripts\activate.bat"
) else (
    echo [WARNING]  No virtual environment found at .\venv or .\.venv.
    echo            Using system Python.
    echo            If dependencies are missing, create a venv first.
    echo.
)

REM ── Environment variable checks ──────────────────────────────────
set "MISSING=0"

if not defined GROQ_API_KEY (
    echo [MISSING]  GROQ_API_KEY is not set.
    echo            This is required for the default LLM provider ^(Groq^).
    echo            Fix:  set GROQ_API_KEY=gsk_your_key_here
    echo.
    set "MISSING=1"
)

if not defined ANTHROPIC_API_KEY (
    echo [MISSING]  ANTHROPIC_API_KEY is not set.
    echo            This is required if you use the Anthropic provider.
    echo            Fix:  set ANTHROPIC_API_KEY=sk-ant-your_key_here
    echo.
    if "!MISSING!"=="1" set "MISSING=2"
)

if "!MISSING!"=="2" (
    echo ──────────────────────────────────────────────────────────────
    echo [ERROR]  Neither GROQ_API_KEY nor ANTHROPIC_API_KEY is set.
    echo          At least one LLM API key is required for the backend
    echo          to handle Q^&A, suggestions, and documentation requests.
    echo.
    echo          Set one ^(or both^) and try again:
    echo            set GROQ_API_KEY=gsk_...
    echo            set ANTHROPIC_API_KEY=sk-ant-...
    echo ──────────────────────────────────────────────────────────────
    exit /b 1
)

REM ── Start the server ─────────────────────────────────────────────
echo ──────────────────────────────────────────────────────────────
echo   Code-RAG backend starting ...
echo   http://127.0.0.1:8000
echo   Press Ctrl+C to stop.
echo ──────────────────────────────────────────────────────────────
echo.

endlocal
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
