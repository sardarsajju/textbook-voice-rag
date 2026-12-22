"""Push-to-talk voice RAG assistant over your indexed textbook.

Pipeline per turn:
  1. Record mic audio (WAV, 16 kHz mono) with sounddevice
  2. Speech-to-Text (STT): Gemini audio transcription
  3. Retrieve top chunks from local ChromaDB (reuses ask.py)
  4. Generate a short, spoken-friendly answer (reuses ask.py)
  5. Text-to-Speech (TTS): edge-tts -> afplay (falls back to macOS 'say')
"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import chromadb
import edge_tts
import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from google import genai
from google.genai import types

from ask import (
    COLLECTION_NAME,
    DB_DIR,
    FALLBACK_MODELS,
    get_env_int,
    generate_with_fallback,
    retrieve_chunks,
)

SAMPLE_RATE = 16000
CHANNELS = 1

STT_SYSTEM_INSTRUCTION = (
    "You are a precise speech-to-text transcriber. "
    "Output ONLY the verbatim spoken question in plain text. "
    "Do not answer the question. If no clear speech is heard, output exactly: [NO_SPEECH]"
)

VOICE_SYSTEM_INSTRUCTION = """You are a friendly spoken textbook tutor on a voice call.
Answer the user's question ONLY using the provided textbook excerpts.
- Keep your answer concise: 2 to 4 clear, natural spoken sentences.
- Do NOT use markdown, bullet points, asterisks, code fences, or LaTeX symbols.
- Describe math or code in plain spoken words (for example, say "a matrix has m rows and n columns" instead of writing LaTeX).
- Mention the page number naturally (for example, "According to page 107...").
- If the excerpts do not contain the answer, say clearly: "I couldn't find that in the indexed pages of the textbook."
"""


def record_until_enter() -> tuple[bytes, float]:
    """Record 16 kHz mono int16 audio until the user presses Enter."""
    frames: list[np.ndarray] = []

    def callback(indata: np.ndarray, _frame_count: int, _time_info: dict, status: sd.CallbackFlags) -> None:
        if status:
            print(f"  [audio] {status}", file=sys.stderr)
        frames.append(indata.copy())

    print("  Recording... speak your question, then press Enter to stop.", flush=True)
    start_time = time.perf_counter()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16", callback=callback):
        input()
    duration = time.perf_counter() - start_time

    if not frames:
        return b"", duration

    audio = np.concatenate(frames, axis=0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # int16 = 2 bytes per sample
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())
    return buf.getvalue(), duration


def transcribe_audio(
    genai_client: genai.Client,
    models_to_try: list[str],
    wav_bytes: bytes,
) -> tuple[str, str]:
    """Transcribe recorded WAV bytes using Gemini multimodal audio input."""
    contents = [
        "Transcribe the spoken question in this audio clip accurately.",
        types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
    ]
    return generate_with_fallback(
        genai_client=genai_client,
        models_to_try=models_to_try,
        prompt=contents,
        system_instruction=STT_SYSTEM_INSTRUCTION,
        temperature=0.0,
    )


def clean_for_speech(text: str) -> str:
    """Strip any stray markdown symbols so TTS reads smoothly."""
    cleaned = re.sub(r"[*_`#]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


async def _synthesize_edge_tts(text: str, voice: str, out_path: Path) -> None:
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(out_path))


def speak_text(text: str, voice: str, offline_tts: bool) -> tuple[float, float, str]:
    """Synthesize and play speech. Returns (tts_gen_seconds, play_seconds, engine_used)."""
    spoken = clean_for_speech(text)
    if not offline_tts:
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                t0 = time.perf_counter()
                asyncio.run(_synthesize_edge_tts(spoken, voice, tmp_path))
                gen_s = time.perf_counter() - t0

                t1 = time.perf_counter()
                subprocess.run(["/usr/bin/afplay", str(tmp_path)], check=True)
                play_s = time.perf_counter() - t1
                return gen_s, play_s, f"edge-tts ({voice})"
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            print(f"  edge-tts unavailable ({exc}); falling back to macOS 'say'...", flush=True)

    t0 = time.perf_counter()
    subprocess.run(["/usr/bin/say", spoken], check=True)
    play_s = time.perf_counter() - t0
    return 0.0, play_s, "macOS say"


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ask your indexed textbook using voice (STT -> RAG -> TTS).")
    parser.add_argument("--top-k", type=int, default=5, help="Number of textbook chunks to retrieve")
    parser.add_argument("--model", default=None, help="Override GEMINI_CHAT_MODEL from .env")
    parser.add_argument("--voice", default="en-US-AriaNeural", help="edge-tts voice name")
    parser.add_argument("--offline-tts", action="store_true", help="Use built-in macOS 'say' instead of edge-tts")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_api_key_here":
        sys.exit("Please paste your GEMINI_API_KEY into .env before running voice_ask.py.")

    if not DB_DIR.exists():
        sys.exit("No database found yet. Run ingest.py first (e.g., python ingest.py --start-page 63 --end-page 120).")

    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception:
        sys.exit("Collection 'textbook' not found. Run ingest.py first.")

    if collection.count() == 0:
        sys.exit("Database is empty. Run ingest.py first.")

    embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    # Prefer fast, low-latency Flash-Lite for voice unless the user overrides via --model
    chat_model = (args.model or "gemini-3.5-flash-lite").strip()
    dimensions = get_env_int("EMBED_DIMENSIONS", 768)
    models_to_try = [chat_model] + [m for m in FALLBACK_MODELS if m != chat_model]
    env_chat_model = os.getenv("GEMINI_CHAT_MODEL", "").strip()
    if env_chat_model and env_chat_model not in models_to_try:
        models_to_try.append(env_chat_model)

    genai_client = genai.Client(api_key=api_key)

    print(f"Voice RAG ready! Loaded {collection.count()} textbook chunks.")
    print(f"TTS: {'macOS say' if args.offline_tts else f'edge-tts ({args.voice})'} | Primary model: {chat_model}")
    print("Press Enter to start speaking, or type 'q' + Enter to quit.\n")

    while True:
        try:
            cmd = input("Press Enter to talk (or 'q' to quit): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if cmd in {"q", "quit", "exit"}:
            print("Bye!")
            break

        try:
            wav_bytes, rec_s = record_until_enter()
        except sd.PortAudioError as exc:
            print(
                f"  Microphone error: {exc}\n"
                "  Check System Settings -> Privacy & Security -> Microphone and allow Terminal/VS Code.\n"
            )
            continue

        if not wav_bytes or rec_s < 0.4:
            print("  Recording too short — try speaking for at least a second.\n")
            continue

        # 1. STT
        t_total_start = time.perf_counter()
        t0 = time.perf_counter()
        question, stt_model = transcribe_audio(genai_client, models_to_try, wav_bytes)
        stt_s = time.perf_counter() - t0
        if stt_model != models_to_try[0]:
            models_to_try = [stt_model] + [m for m in models_to_try if m != stt_model]

        if not question or "[NO_SPEECH]" in question:
            print("  I didn't catch clear speech. Try again.\n")
            continue
        print(f"\nYou (heard): {question}")

        # 2. Retrieve from ChromaDB
        t1 = time.perf_counter()
        chunks = retrieve_chunks(
            genai_client=genai_client,
            collection=collection,
            question=question,
            embed_model=embed_model,
            dimensions=dimensions,
            top_k=args.top_k,
        )
        retrieve_s = time.perf_counter() - t1

        # 3. Generate spoken-style answer
        context = "\n\n---\n\n".join(
            f"[Excerpt {i} | Page {c['page']} | {c['section']}]\n{c['text']}"
            for i, c in enumerate(chunks, start=1)
        )
        prompt = (
            f"Textbook excerpts:\n\n{context}\n\n"
            f"Spoken question: {question}\n\n"
            "Give a short, natural spoken answer using only the excerpts above."
        )

        t2 = time.perf_counter()
        answer, llm_model = generate_with_fallback(
            genai_client=genai_client,
            models_to_try=models_to_try,
            prompt=prompt,
            system_instruction=VOICE_SYSTEM_INSTRUCTION,
            temperature=0.2,
        )
        llm_s = time.perf_counter() - t2
        if llm_model != models_to_try[0]:
            models_to_try = [llm_model] + [m for m in models_to_try if m != llm_model]

        print("\n" + "=" * 60)
        print(f"Bot: {clean_for_speech(answer)}")
        if llm_model != chat_model or stt_model != chat_model:
            print(f"  (Models used — STT: {stt_model}, Answer: {llm_model})")
        print("\nSources used:")
        for i, c in enumerate(chunks, start=1):
            print(f"  {i}. p. {c['page']} — {c['section']} (similarity: {c['similarity']:.2f})")

        # 4. TTS + Playback
        tts_gen_s, play_s, tts_engine = speak_text(answer, args.voice, args.offline_tts)
        first_audio_s = stt_s + retrieve_s + llm_s + tts_gen_s
        print(
            f"\nLatency before bot spoke: {first_audio_s:.2f}s "
            f"(STT {stt_s:.2f}s | Retrieve {retrieve_s:.2f}s | Answer {llm_s:.2f}s | "
            f"TTS {tts_gen_s:.2f}s via {tts_engine}; played {play_s:.2f}s)"
        )
        print(f"Total turn wait (incl. playback): {time.perf_counter() - t_total_start:.2f}s")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
