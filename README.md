# Code-Aware RAG — Local Backend + Chrome Extension

A local-first system that lets you **chat with the source code** of any
GitHub repository, directly from your browser. Ask questions about a
codebase, get pattern-aware code suggestions, and generate documentation
— all powered by a FastAPI backend running on your own machine.

## How it works

```
┌─────────────────────┐        HTTP (localhost)        ┌──────────────────┐
│  Chrome Extension   │  ◄──────────────────────────►  │  FastAPI Backend  │
│  (sidebar on        │     /repos/check               │  (api.py)         │
│   github.com)       │     /repos/ingest               │                  │
│                     │     /qa/ask                     │  ChromaDB (local) │
│                     │     /suggestions/generate       │  Embedding model  │
│                     │     /docs/generate              │  LLM API (Groq/   │
└─────────────────────┘                                │   Anthropic)      │
                                                       └──────────────────┘
```

1. **Browse** to any GitHub repository in Chrome.
2. **Click** the Code-RAG extension icon — it detects the repo automatically.
3. **Index** the repo (one-time, ~30–60 s for a typical project).
4. **Ask questions**, get code suggestions, or generate docs — all grounded
   in the actual source code.

## Quick start

### 1. Set your API key

```bash
# Windows
set GROQ_API_KEY=gsk_your_key_here

# macOS / Linux
export GROQ_API_KEY=gsk_your_key_here
```

### 2. Start the backend

```bash
# Windows
start.bat

# macOS / Linux
chmod +x start.sh   # one-time
./start.sh
```

You should see:
```
Code-RAG backend starting ...
http://127.0.0.1:8000
Press Ctrl+C to stop.
```

### 3. Load the Chrome extension

1. Open `chrome://extensions` in Chrome.
2. Enable **Developer mode** (toggle in top-right).
3. Click **Load unpacked** → select the `chrome_extension/` folder.
4. Pin the extension icon (puzzle piece → pin).

### 4. Use it

Navigate to any GitHub repository, click the extension icon, and follow
the prompts.

## Project structure

```
Code_Aware_RAG/
├── api.py                 # FastAPI backend (all endpoints)
├── pipeline.py            # End-to-end indexing pipeline
├── repo_ingest.py         # Clone + file discovery
├── repo_check.py          # Pre-index check + collection name derivation
├── ast_parser.py          # Tree-sitter parsing
├── chunk_extractor.py     # Code chunk extraction
├── embed_and_store.py     # Embedding + ChromaDB storage
├── qa_engine.py           # RAG Q&A with LLM
├── code_suggester.py      # Pattern-aware code suggestions
├── doc_generator.py       # Documentation generation
├── start.bat / start.sh   # Convenience start scripts
├── requirements.txt       # Python dependencies
├── chroma_db/             # Persisted vector database (auto-created)
├── cloned_repos/          # Local repo clones (auto-created)
│
├── chrome_extension/      # Chrome extension (Manifest V3)
│   ├── manifest.json
│   ├── content.js         # Repo detection on github.com
│   ├── background.js      # Service worker + backend URL
│   ├── popup.html/css/js  # Sidebar UI
│   └── icons/
│
├── README_LOCAL_USE.md    # Detailed local setup guide
├── FULL_FLOW_CHECKLIST.md # End-to-end integration test results
└── STAGE_*_NOTES.md       # Build stage documentation
```

## More information

- **[README_LOCAL_USE.md](README_LOCAL_USE.md)** — Detailed setup
  instructions, troubleshooting, and what to do when things go wrong.
- **[FULL_FLOW_CHECKLIST.md](FULL_FLOW_CHECKLIST.md)** — Step-by-step
  integration test checklist with real test results.
- **[STAGE_EXT_3_NOTES.md](STAGE_EXT_3_NOTES.md)** — How to load the
  extension in Chrome and verify repo detection.
- **[STAGE_EXT_4_NOTES.md](STAGE_EXT_4_NOTES.md)** — Sidebar UI state
  machine and architecture.

## Design principles

- **Local-first**: All data stays on your machine. No cloud service, no
  telemetry, no accounts.
- **No authentication**: The backend runs on `127.0.0.1` only — not
  accessible from the network.
- **Persistence**: Indexed repos survive server restarts (ChromaDB stores
  data on disk in `./chroma_db/`).
- **Minimal permissions**: The extension only requests `activeTab`,
  `scripting`, and `storage` — scoped to `github.com` and `localhost`.
