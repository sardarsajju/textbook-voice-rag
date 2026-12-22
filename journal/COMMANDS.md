# Project Commands Cheat Sheet

Copy-paste guide for starting, stopping, and managing your Textbook RAG + Voice Walkie-Talkie project.

> **Always make sure your terminal is inside the project folder first:**
> ```bash
> cd /Users/mahaboobsajjadalishaik/AI
> ```

---

## 1. Everyday Start — Walkie-Talkie React App (2 Terminals)

### Terminal 1 — Start the Python Backend (API)
```bash
cd /Users/mahaboobsajjadalishaik/AI
source .venv/bin/activate
uvicorn server:app --reload --port 8000
```
- You should see `(.venv)` at the start of your prompt and `Uvicorn running on http://127.0.0.1:8000`.
- **Keep this terminal open** while using the app.

### Terminal 2 — Start the React Walkie-Talkie UI
```bash
cd /Users/mahaboobsajjadalishaik/AI/web
npm run dev
```
- Open **http://localhost:5173** in Chrome, Safari, or Arc.
- Allow **Microphone permission** when your browser asks.
- Press **PTT** (or **`Space`**) to talk!

### How to Stop Both Servers
Click inside each terminal and press **`Ctrl + C`**.

---

## 2. Terminal-Only Modes (Optional)

Always activate the virtual environment first:
```bash
cd /Users/mahaboobsajjadalishaik/AI
source .venv/bin/activate
```

### Text Q&A (`ask.py`)
```bash
# Interactive chat (type 'exit' to quit)
python ask.py

# Single question
python ask.py "What is the difference between a vector, matrix, and tensor?"

# Retrieve more chunks or pick a specific model
python ask.py --top-k 8 --model gemini-3.5-flash-lite "What is a norm?"
```

### Voice Q&A in Terminal (`voice_ask.py`)
```bash
# Default voice (edge-tts, Aria)
python voice_ask.py

# Offline macOS built-in voice (no TTS internet call)
python voice_ask.py --offline-tts

# Different voice
python voice_ask.py --voice en-US-GuyNeural
```

---

## 3. Indexing More Textbook Pages (`ingest.py`)

Already indexed: **pages 63–120 (87 chunks)** in `rag_db/`.
Safe to re-run anytime — already-indexed chunks are **skipped automatically**.

```bash
cd /Users/mahaboobsajjadalishaik/AI
source .venv/bin/activate

# Preview extraction without calling Gemini API (free, instant test)
python ingest.py --start-page 121 --end-page 140 --dry-run

# Index the next batch of pages (adds to rag_db/)
python ingest.py --start-page 121 --end-page 200

# If you hit Gemini free-tier rate limits, slow down batches:
python ingest.py --start-page 121 --end-page 200 --batch-size 15 --delay 3.0

# Start completely fresh (WARNING: deletes existing rag_db index!)
python ingest.py --reset --start-page 63 --end-page 120
```

---

## 4. Check Backend Health Quickly

While Terminal 1 (`uvicorn`) is running:
- Open **http://127.0.0.1:8000/api/health** in your browser — you should see `"ready": true` and `"chunks": 87`.

---

## 5. First-Time Setup (Only if recreating `.venv` or moving laptops)

```bash
cd /Users/mahaboobsajjadalishaik/AI

# Python setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# React setup
cd web
npm install
npm run build   # optional production build check
```
Then copy `.env.example` to `.env` and paste your `GEMINI_API_KEY`.

---

## 6. Common Beginner Mistakes & Quick Fixes

| Error / Problem | Fix |
|---|---|
| `command not found: uvicorn` or `ModuleNotFoundError` | You forgot to run `source .venv/bin/activate` in that terminal. |
| `No such file or directory: web` | Run `cd /Users/mahaboobsajjadalishaik/AI` first. |
| `Address already in use` on port `8000` | The backend is already running in another terminal — stop it with `Ctrl + C`. |
| Walkie-Talkie says `Start server.py on port 8000` | Make sure Terminal 1 (`uvicorn server:app --reload --port 8000`) is running. |
| `GEMINI_API_KEY is missing` | Open `.env` and make sure your key is pasted without extra quotes or spaces, then restart `uvicorn`. |
| Want to leave Python virtual environment | Run `deactivate`. |

---

## 7. Git & GitHub Commands

### First-Time Push (Already Done!)
```bash
cd /Users/mahaboobsajjadalishaik/AI
git init -b main
git status          # Confirm .env, .venv/, rag_db/, web/node_modules/, *.pdf are NOT listed!
git add .
git commit -m "Initial commit: Textbook RAG, voice bot, and Walkie-Talkie UI"
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### Everyday Updates (After Making Changes)
```bash
cd /Users/mahaboobsajjadalishaik/AI
git status          # Always check what changed (never commit .env!)
git add .
git commit -m "Describe what you changed"
git push
```

### Check What's Protected by `.gitignore`
These stay on your Mac only and are **never** pushed to GitHub:
- `.env` (contains your secret `GEMINI_API_KEY`)
- `.venv/`, `rag_db/`, `__pycache__/`
- `web/node_modules/`, `web/dist/`, `web/.vite/`
- `*.pdf` (81 MB textbook — download from `d2l.ai` instead)
- `.vscode/`

