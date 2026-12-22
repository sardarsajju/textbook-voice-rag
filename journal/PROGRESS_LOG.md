# AI Learning & Build Progress Log

Master index of every session by date. Each date links to the complete, pin-to-pin conversation transcript in this folder.

- **Quick Start & All Commands:** [COMMANDS.md](./COMMANDS.md)

---

## 2026-12-22 — Textbook RAG + Voice Bot + React Walkie-Talkie UI

- **Full Transcript:** [2026-12-22.md](./2026-12-22.md) (18 user turns, complete pin-to-pin record with timestamps)
- **Long-Term Goal:** Build & integrate an **AI e-commerce tool-calling bot** (e.g., *"add ice cream to my cart"* using past orders / popular items) and **AI customer call support bot**.

### What We Built Today
1. **Downloaded legally licensed textbook:** `Dive-into-Deep-Learning-pytorch.pdf` (CC BY-SA 4.0 text, 3,251 pages).
2. **Text RAG Pipeline (plain Python, no LangChain):**
   - `ingest.py` — PyMuPDF extraction, TOC section tagging, dotted-TOC noise filtering, Unicode hyphen cleanup, overlapping chunks, batched Gemini embeddings (`gemini-embedding-001`, 768 dims) with retry/resume, stored in local ChromaDB (`rag_db/`).
   - Indexed pages **63–120** → **87 chunks** ready in `rag_db/`.
   - `ask.py` — cosine retrieval + grounded citations + automatic retry/fallback (`gemini-3.8-flash` → `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite`).
3. **Voice RAG Pipeline:**
   - `voice_ask.py` — push-to-talk mic capture (`sounddevice` + `numpy` + `wave`, 16 kHz mono WAV), Gemini multimodal STT, RAG lookup, voice-tuned spoken answer prompt, `edge-tts` (`en-US-AriaNeural`) played via `/usr/bin/afplay` (fallback to macOS `/usr/bin/say`), per-stage latency readout, and sticky working-model promotion.
4. **React Walkie-Talkie UI:**
   - `server.py` — FastAPI backend exposing `/api/health`, `/api/voice`, and `/api/ask` (reuses `rag_db`, `ask.py`, and `voice_ask.py`).
   - `web/` — React 19 + Vite retro-modern Walkie-Talkie UI (`WalkieTalkie.jsx`, `App.jsx`, `audio.js`, `App.css`) with antenna, LED status, LCD waveform & latency bar, Hold/Tap PTT + `Space` shortcut, synthesized TX/roger chirps, Stop Audio interrupt button, voice picker, Replay buttons, Source Cards, and text fallback.
5. **Saved Docs & Pushed to GitHub:**
   - Created `journal/` (`2026-12-22.md`, `PROGRESS_LOG.md`, `COMMANDS.md`).
   - Updated `.gitignore` to exclude `.env`, `.venv/`, `rag_db/`, `web/node_modules/`, `web/dist/`, `web/.vite/`, `*.pdf`, and `.vscode/`.
   - Pushed project safely to GitHub!

### Key Lessons Learned
- **RAG ≠ Training:** RAG searches your documents at question time instead of retraining model weights.
- **No GPU needed with APIs:** Heavy model compute runs on Google's GPUs; your MacBook Air M1 (8 GB RAM) only runs lightweight Python, ChromaDB, and React.
- **Plain Python before frameworks:** Understanding ingestion, embeddings, retrieval, prompting, STT/TTS, and latency first makes LangChain/LangGraph easy to adopt later when you truly need multi-step agents or branching flows.
- **Voice prompts ≠ Text prompts:** Strip markdown/LaTeX and write short, natural spoken sentences.
- **Production reminders:** Use paid/private API tiers for real customer data, never let the LLM decide `user_id` or prices, ask confirmation before checkout/refunds, add human handoff, and build eval tests.

### How to Resume Tomorrow
```bash
# Terminal 1 — FastAPI backend
source .venv/bin/activate
uvicorn server:app --reload --port 8000

# Terminal 2 — React Walkie-Talkie UI
cd web
npm run dev
# Open http://localhost:5173
```

### Next Session Plan
- [ ] Build a mock **Ice Cream / Grocery Store backend** (products, popular items, past orders, live cart, return/delivery FAQ).
- [ ] Wire **Gemini tool/function calling** (`get_past_orders`, `search_products`, `add_to_cart`, `search_store_faq`) directly into `server.py`.
- [ ] Display a **Live Cart** panel next to the Walkie-Talkie in React so saying *"add my usual ice cream"* actually updates the cart live.
