"""Ask questions against the indexed textbook using ChromaDB + Gemini."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

DB_DIR = Path(__file__).parent / "rag_db"
COLLECTION_NAME = "textbook"
FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")

SYSTEM_INSTRUCTION = """You are a helpful textbook study assistant.
Answer the user's question ONLY using the provided textbook excerpts.
- Cite sources inline using their page numbers, e.g. (p. 42).
- Explain concepts clearly and keep equations or code accurate to the excerpts.
- If the provided excerpts do not contain enough information to answer, say clearly: "I couldn't find the answer in the indexed pages of the textbook." Do not guess from outside knowledge.
"""


def get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def retrieve_chunks(
    genai_client: genai.Client,
    collection: chromadb.Collection,
    question: str,
    embed_model: str,
    dimensions: int,
    top_k: int,
) -> list[dict]:
    query_resp = genai_client.models.embed_content(
        model=embed_model,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=dimensions,
        ),
    )
    query_vector = query_resp.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    items: list[dict] = []
    for doc, meta, dist in zip(docs, metas, dists):
        similarity = max(0.0, 1.0 - float(dist))
        items.append(
            {
                "text": doc,
                "page": meta.get("page", "?"),
                "section": meta.get("section", "Unknown section"),
                "similarity": similarity,
            }
        )
    return items


def generate_with_fallback(
    genai_client: genai.Client,
    models_to_try: list[str],
    prompt: str | list,
    system_instruction: str = SYSTEM_INSTRUCTION,
    temperature: float = 0.2,
) -> tuple[str, str]:
    last_err: Exception | None = None
    for model in models_to_try:
        for attempt in range(2):
            try:
                response = genai_client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                    ),
                )
                return response.text.strip(), model
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                is_transient = any(
                    code in msg for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500")
                )
                is_missing = "404" in msg or "NOT_FOUND" in msg
                if is_missing:
                    print(f"  Model {model} unavailable, trying next...", flush=True)
                    break
                if is_transient and attempt == 0:
                    print(f"  {model} busy (temporary spike), retrying in 2s...", flush=True)
                    time.sleep(2)
                    continue
                if is_transient:
                    print(f"  {model} still busy, falling back to next model...", flush=True)
                    break
                raise
    raise last_err if last_err is not None else RuntimeError("No Gemini model succeeded.")


def answer_question(
    genai_client: genai.Client,
    collection: chromadb.Collection,
    question: str,
    embed_model: str,
    chat_model: str,
    dimensions: int,
    top_k: int,
) -> None:
    chunks = retrieve_chunks(
        genai_client=genai_client,
        collection=collection,
        question=question,
        embed_model=embed_model,
        dimensions=dimensions,
        top_k=top_k,
    )

    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Excerpt {i} | Page {chunk['page']} | {chunk['section']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    prompt = (
        f"Textbook excerpts:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the excerpts above and cite page numbers."
    )

    models_to_try = [chat_model] + [m for m in FALLBACK_MODELS if m != chat_model]
    answer_text, used_model = generate_with_fallback(genai_client, models_to_try, prompt)

    print("\n" + "=" * 60)
    print(answer_text)
    if used_model != chat_model:
        print(f"\n(Answered using fallback model: {used_model})")
    print("\nSources used:")
    for i, chunk in enumerate(chunks, start=1):
        print(f"  {i}. p. {chunk['page']} — {chunk['section']} (similarity: {chunk['similarity']:.2f})")
    print("=" * 60 + "\n")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ask questions about your indexed textbook.")
    parser.add_argument("question", nargs="*", help="Optional single question (omit for interactive chat)")
    parser.add_argument("--top-k", type=int, default=6, help="Number of textbook chunks to retrieve")
    parser.add_argument("--model", default=None, help="Override GEMINI_CHAT_MODEL from .env")
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_api_key_here":
        sys.exit("Please paste your GEMINI_API_KEY into .env before running ask.py.")

    if not DB_DIR.exists():
        sys.exit("No database found yet. Run ingest.py first (e.g., python ingest.py --end-page 60).")

    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception:
        sys.exit("Collection 'textbook' not found. Run ingest.py first.")

    if collection.count() == 0:
        sys.exit("Database is empty. Run ingest.py first.")

    embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    chat_model = (args.model or os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")).strip()
    dimensions = get_env_int("EMBED_DIMENSIONS", 768)

    genai_client = genai.Client(api_key=api_key)

    if args.question:
        question = " ".join(args.question).strip()
        answer_question(genai_client, collection, question, embed_model, chat_model, dimensions, args.top_k)
        return

    print(f"Loaded {collection.count()} textbook chunks. Model: {chat_model}")
    print("Ask a question (type 'exit' to quit).\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break
        answer_question(genai_client, collection, question, embed_model, chat_model, dimensions, args.top_k)


if __name__ == "__main__":
    main()
