# Running the Code-RAG Backend Locally

This guide explains how to start the Code-Aware RAG backend on your own
machine. The backend must be running before the Chrome extension can talk
to it.

---

## One-Time Setup

### 1. Install Python dependencies

If you haven't already, create a virtual environment and install the
project's requirements:

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Windows
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your API key(s)

The backend needs at least one LLM API key to answer questions, generate
suggestions, and produce documentation. **Groq** is the default provider,
so setting `GROQ_API_KEY` is the simplest way to get started.

```bash
# macOS / Linux  (add to ~/.bashrc or ~/.zshrc to persist across sessions)
export GROQ_API_KEY=gsk_your_key_here

# Windows  (use setx instead of set to persist across sessions)
set GROQ_API_KEY=gsk_your_key_here
```

If you also want to use the Anthropic provider, set `ANTHROPIC_API_KEY`
the same way:

```bash
export ANTHROPIC_API_KEY=sk-ant-your_key_here   # macOS / Linux
set ANTHROPIC_API_KEY=sk-ant-your_key_here       # Windows
```

### 3. Make the start script executable (macOS / Linux only)

This is a one-time step — you only need to do it once:

```bash
chmod +x start.sh
```

Windows users do not need this step; `.bat` files are executable by
default.

---

## Starting the Server

Open a terminal, navigate to the project folder, and run the start
script:

```bash
# macOS / Linux
./start.sh

# Windows
start.bat
```

The script will:
1. Activate your virtual environment if it finds one at `./venv` or
   `./.venv`.
2. Check that at least one LLM API key is set.
3. Start the server on `http://127.0.0.1:8000` with auto-reload enabled.

### What success looks like

When everything is working, you'll see output similar to this:

```
[OK]  Activating virtual environment (./venv) ...
──────────────────────────────────────────────────────────────
  Code-RAG backend starting ...
  http://127.0.0.1:8000
  Press Ctrl+C to stop.
──────────────────────────────────────────────────────────────

INFO:     Will watch for changes in these directories: ['/path/to/Code_Aware_RAG']
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [12345] using StatReload
INFO:     Started server process [12346]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

The server is now running. Leave this terminal open — the Chrome
extension will connect to it automatically. Press **Ctrl+C** when you're
done to stop it.

### What a missing API key looks like

If neither `GROQ_API_KEY` nor `ANTHROPIC_API_KEY` is set, the script
refuses to start and tells you exactly what's wrong:

```
[MISSING]  GROQ_API_KEY is not set.
           This is required for the default LLM provider (Groq).
           Fix:  export GROQ_API_KEY=gsk_your_key_here

[MISSING]  ANTHROPIC_API_KEY is not set.
           This is required if you use the Anthropic provider.
           Fix:  export ANTHROPIC_API_KEY=sk-ant-your_key_here

──────────────────────────────────────────────────────────────
[ERROR]  Neither GROQ_API_KEY nor ANTHROPIC_API_KEY is set.
         At least one LLM API key is required for the backend
         to handle Q&A, suggestions, and documentation requests.

         Set one (or both) and try again:
           export GROQ_API_KEY=gsk_...
           export ANTHROPIC_API_KEY=sk-ant-...
──────────────────────────────────────────────────────────────
```

Set the variable as shown, then run the script again.

### What happens if you run it twice

If the server is already running in another terminal and you try to start
it again, uvicorn will print an error like:

```
ERROR:    [Errno 10048] error while attempting to bind on address
          ('127.0.0.1', 8000): only one usage of each socket address
          is normally permitted
```

This just means the server is already running — switch to the other
terminal window where it's active.

---

## Stopping the Server

Press **Ctrl+C** in the terminal where the server is running. You'll see:

```
INFO:     Shutting down
INFO:     Finished server process [12346]
```

The server is now stopped. The Chrome extension will not be able to
connect until you start it again.

---

## Quick Reference

| Action             | macOS / Linux               | Windows                      |
|--------------------|-----------------------------|------------------------------|
| Start server       | `./start.sh`                | `start.bat`                  |
| Stop server        | `Ctrl+C`                    | `Ctrl+C`                     |
| Set Groq key       | `export GROQ_API_KEY=...`   | `set GROQ_API_KEY=...`       |
| Set Anthropic key  | `export ANTHROPIC_API_KEY=...` | `set ANTHROPIC_API_KEY=...` |
