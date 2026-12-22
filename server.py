"""FastAPI backend for the Walkie-Talkie Textbook RAG React UI.

Reuses the existing ChromaDB index (rag_db/) and helpers from ask.py and voice_ask.py.
Run with:
    source .venv/bin/activate
    uvicorn server:app --reload --port 8000
"""

from __future__ import annotations

import base64
import os
import tempfile
import time
from pathlib import Path

import chromadb
import edge_tts
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel

from ask import (
    COLLECTION_NAME,
    DB_DIR,
    FALLBACK_MODELS,
    SYSTEM_INSTRUCTION,
    generate_with_fallback,
    get_env_int,
    retrieve_chunks,
)
from voice_ask import (
    STT_SYSTEM_INSTRUCTION,
    VOICE_SYSTEM_INSTRUCTION,
    clean_for_speech,
)

load_dotenv()

AVAILABLE_VOICES = [
    {"id": "en-US-AriaNeural", "label": "Aria (US)"},
    {"id": "en-US-GuyNeural", "label": "Guy (US)"},
    {"id": "en-GB-SoniaNeural", "label": "Sonia (UK)"},
    {"id": "en-IN-NeerjaNeural", "label": "Neerja (IN)"},
    {"id": "en-IN-PrabhatNeural", "label": "Prabhat (IN)"},
]

app = FastAPI(title="Textbook Walkie-Talkie RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
        self.dimensions = get_env_int("EMBED_DIMENSIONS", 768)
        default_chat = os.getenv("VOICE_CHAT_MODEL", "gemini-3.5-flash-lite").strip()
        self.models_to_try = [default_chat] + [m for m in FALLBACK_MODELS if m != default_chat]
        env_chat = os.getenv("GEMINI_CHAT_MODEL", "").strip()
        if env_chat and env_chat not in self.models_to_try:
            self.models_to_try.append(env_chat)

        self.genai_client: genai.Client | None = None
        self.collection: chromadb.Collection | None = None

    def ensure_ready(self) -> tuple[genai.Client, chromadb.Collection]:
        if not self.api_key or self.api_key == "paste_your_api_key_here":
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY is missing in .env. Please add your key and restart server.py.",
            )
        if self.genai_client is None:
            self.genai_client = genai.Client(api_key=self.api_key)
        if self.collection is None:
            if not DB_DIR.exists():
                raise HTTPException(
                    status_code=500,
                    detail="rag_db/ not found. Run ingest.py first to index the textbook.",
                )
            chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
            try:
                self.collection = chroma_client.get_collection(name=COLLECTION_NAME)
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Collection '{COLLECTION_NAME}' not found. Run ingest.py first.",
                ) from exc
        if self.collection.count() == 0:
            raise HTTPException(status_code=500, detail="Database is empty. Run ingest.py first.")
        return self.genai_client, self.collection

    def promote_model(self, model_name: str) -> None:
        if model_name and model_name != self.models_to_try[0]:
            self.models_to_try = [model_name] + [m for m in self.models_to_try if m != model_name]


state = AppState()


async def synthesize_mp3_base64(text: str, voice: str) -> tuple[str | None, float]:
    """Generate MP3 audio bytes with edge-tts and return base64 string."""
    spoken = clean_for_speech(text)
    if not spoken:
        return None, 0.0
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        communicate = edge_tts.Communicate(spoken, voice)
        await communicate.save(str(tmp_path))
        audio_bytes = tmp_path.read_bytes()
        return base64.b64encode(audio_bytes).decode("ascii"), time.perf_counter() - t0
    finally:
        tmp_path.unlink(missing_ok=True)


def run_rag_answer(
    question: str,
    top_k: int,
    spoken_style: bool,
) -> tuple[str, list[dict], str, float, float]:
    genai_client, collection = state.ensure_ready()

    t_ret = time.perf_counter()
    chunks = retrieve_chunks(
        genai_client=genai_client,
        collection=collection,
        question=question,
        embed_model=state.embed_model,
        dimensions=state.dimensions,
        top_k=max(1, min(12, top_k)),
    )
    retrieve_s = time.perf_counter() - t_ret

    context = "\n\n---\n\n".join(
        f"[Excerpt {i} | Page {c['page']} | {c['section']}]\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    if spoken_style:
        prompt = (
            f"Textbook excerpts:\n\n{context}\n\n"
            f"Spoken question: {question}\n\n"
            "Give a short, natural spoken answer using only the excerpts above."
        )
        instruction = VOICE_SYSTEM_INSTRUCTION
    else:
        prompt = (
            f"Textbook excerpts:\n\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the excerpts above and cite page numbers."
        )
        instruction = SYSTEM_INSTRUCTION

    t_llm = time.perf_counter()
    answer, used_model = generate_with_fallback(
        genai_client=genai_client,
        models_to_try=state.models_to_try,
        prompt=prompt,
        system_instruction=instruction,
        temperature=0.2,
    )
    llm_s = time.perf_counter() - t_llm
    state.promote_model(used_model)

    return answer, chunks, used_model, retrieve_s, llm_s


class TextQuestion(BaseModel):
    question: str
    voice: str = "en-US-AriaNeural"
    top_k: int = 5
    speak: bool = True


@app.get("/api/health")
def health() -> dict:
    try:
        _, collection = state.ensure_ready()
        chunk_count = collection.count()
        ready = True
        error = None
    except HTTPException as exc:
        chunk_count = 0
        ready = False
        error = exc.detail
    return {
        "ready": ready,
        "chunks": chunk_count,
        "model": state.models_to_try[0],
        "voices": AVAILABLE_VOICES,
        "error": error,
    }


@app.post("/api/voice")
async def voice_query(
    audio: UploadFile = File(...),
    voice: str = Form("en-US-AriaNeural"),
    top_k: int = Form(5),
) -> dict:
    genai_client, _ = state.ensure_ready()
    audio_bytes = await audio.read()
    if len(audio_bytes) < 1000:
        raise HTTPException(status_code=400, detail="Audio clip was too short. Hold and speak for at least a second.")

    mime_type = audio.content_type or "audio/wav"
    if "wav" in mime_type:
        mime_type = "audio/wav"
    elif "webm" in mime_type:
        mime_type = "audio/webm"
    elif "mp4" in mime_type or "m4a" in mime_type:
        mime_type = "audio/mp4"

    # 1. STT
    t_stt = time.perf_counter()
    contents = [
        "Transcribe the spoken question in this audio clip accurately.",
        types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
    ]
    transcript, stt_model = generate_with_fallback(
        genai_client=genai_client,
        models_to_try=state.models_to_try,
        prompt=contents,
        system_instruction=STT_SYSTEM_INSTRUCTION,
        temperature=0.0,
    )
    stt_s = time.perf_counter() - t_stt
    state.promote_model(stt_model)

    if not transcript or "[NO_SPEECH]" in transcript:
        raise HTTPException(status_code=422, detail="Didn't catch clear speech — try speaking a little closer to the mic.")

    # 2 & 3. Retrieve + Answer
    answer, chunks, llm_model, retrieve_s, llm_s = run_rag_answer(
        question=transcript,
        top_k=top_k,
        spoken_style=True,
    )
    spoken_text = clean_for_speech(answer)

    # 4. TTS (edge-tts -> base64 MP3)
    tts_error = None
    audio_b64 = None
    tts_s = 0.0
    try:
        audio_b64, tts_s = await synthesize_mp3_base64(spoken_text, voice)
    except Exception as exc:
        tts_error = str(exc)

    return {
        "transcript": transcript,
        "answer": spoken_text,
        "sources": chunks,
        "audio_base64": audio_b64,
        "audio_mime": "audio/mpeg",
        "tts_error": tts_error,
        "models": {"stt": stt_model, "llm": llm_model},
        "latency": {
            "stt": round(stt_s, 2),
            "retrieve": round(retrieve_s, 2),
            "llm": round(llm_s, 2),
            "tts": round(tts_s, 2),
            "total": round(stt_s + retrieve_s + llm_s + tts_s, 2),
        },
    }


@app.post("/api/ask")
async def text_query(payload: TextQuestion) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer, chunks, llm_model, retrieve_s, llm_s = run_rag_answer(
        question=question,
        top_k=payload.top_k,
        spoken_style=payload.speak,
    )
    spoken_text = clean_for_speech(answer) if payload.speak else answer

    audio_b64 = None
    tts_s = 0.0
    tts_error = None
    if payload.speak:
        try:
            audio_b64, tts_s = await synthesize_mp3_base64(spoken_text, payload.voice)
        except Exception as exc:
            tts_error = str(exc)

    return {
        "transcript": question,
        "answer": spoken_text,
        "sources": chunks,
        "audio_base64": audio_b64,
        "audio_mime": "audio/mpeg",
        "tts_error": tts_error,
        "models": {"stt": None, "llm": llm_model},
        "latency": {
            "stt": 0.0,
            "retrieve": round(retrieve_s, 2),
            "llm": round(llm_s, 2),
            "tts": round(tts_s, 2),
            "total": round(retrieve_s + llm_s + tts_s, 2),
        },
    }
