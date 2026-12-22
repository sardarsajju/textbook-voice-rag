# Textbook RAG (Gemini + ChromaDB)

Local RAG pipeline for [Dive-into-Deep-Learning-pytorch.pdf](Dive-into-Deep-Learning-pytorch.pdf).

## 1. Add your free Gemini API key
Open `.env` and replace `paste_your_api_key_here` with your key from Google AI Studio.

## 2. Activate the virtual environment
```bash
source .venv/bin/activate
```

## 3. Index the textbook
`Dive-into-Deep-Learning-pytorch.pdf` has **3,251 pages**. Content starts on page 63 (Introduction) and Preliminaries on page 82.

Start fast with Introduction + Preliminaries (~58 pages) to test everything right away:
```bash
python ingest.py --start-page 63 --end-page 120
```
To index a bigger range (safe to stop and resume anytime — already-indexed chunks are skipped):
```bash
python ingest.py --start-page 63 --end-page 400
```
If you hit free-tier rate limits, slow down batches:
```bash
python ingest.py --start-page 63 --end-page 400 --batch-size 15 --delay 3.0
```
Preview extraction without calling the API:
```bash
python ingest.py --start-page 82 --end-page 90 --dry-run
```

## 4. Ask questions
Interactive mode:
```bash
python ask.py
```
Single question:
```bash
python ask.py "What is automatic differentiation?"
```

## 5. Voice mode (ask out loud, hear the answer)
```bash
python voice_ask.py
```
Press **Enter** to start recording, speak your question, then press **Enter** again to stop. It transcribes your voice, searches `rag_db`, speaks a concise answer, and prints the latency breakdown for each step.

For instant offline speech (macOS built-in voice):
```bash
python voice_ask.py --offline-tts
```

## 6. Walkie-Talkie React UI
Run the Python API backend in one terminal:
```bash
source .venv/bin/activate
uvicorn server:app --reload --port 8000
```
Run the React UI in a second terminal:
```bash
cd web
npm run dev
```
Then open **http://localhost:5173** and press **PTT** (or `Space`) to talk!


