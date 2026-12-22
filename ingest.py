"""Parse a PDF textbook, chunk it with metadata, embed via Gemini, and store in ChromaDB."""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from bisect import bisect_right
from pathlib import Path

import chromadb
import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import types

DB_DIR = Path(__file__).parent / "rag_db"
COLLECTION_NAME = "textbook"


def get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def build_toc_lookup(doc: pymupdf.Document) -> tuple[list[int], list[str]]:
    """Map PDF 1-based page numbers to the most specific heading active on that page."""
    toc = doc.get_toc(simple=True) or []
    pages: list[int] = []
    labels: list[str] = []
    stack: dict[int, str] = {}

    for level, title, page in toc:
        if page < 1:
            continue
        clean_title = " ".join(title.split())
        stack[level] = clean_title
        for deeper in [k for k in stack if k > level]:
            del stack[deeper]
        breadcrumb = " > ".join(stack[k] for k in sorted(stack)[:2])
        if pages and pages[-1] == page:
            labels[-1] = breadcrumb
        else:
            pages.append(page)
            labels.append(breadcrumb)
    return pages, labels


def section_for_page(page_num: int, toc_pages: list[int], toc_labels: list[str]) -> str:
    if not toc_pages:
        return "Unknown section"
    idx = bisect_right(toc_pages, page_num) - 1
    return toc_labels[idx] if idx >= 0 else "Front matter"


def clean_text(raw: str) -> str:
    # Fix words split across lines by ASCII or Unicode hyphens (e.g., "hospi‑\ntal")
    text = re.sub(r"([A-Za-z])[-\u2010\u2011\u00ad]\n([a-z])", r"\1\2", raw)
    # Normalize non-breaking hyphen to ASCII hyphen for cleaner search/embeddings
    text = text.replace("\u2011", "-").replace("\u2010", "-")
    # Collapse excessive blank lines and trailing spaces
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text along paragraph/sentence boundaries where possible."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking on paragraph, newline, or sentence end inside the last 30%
            window_start = start + int(chunk_size * 0.7)
            cut = -1
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, window_start, end)
                if pos != -1:
                    cut = pos + len(sep)
                    break
            if cut > start:
                end = cut

        piece = text[start:end].strip()
        if len(piece) >= 60:
            chunks.append(piece)

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def is_toc_noise(text: str) -> bool:
    """Skip table-of-contents lines packed with dotted leaders like '. . . . .'."""
    return text.count(". .") >= 8


def extract_chunks(
    pdf_path: Path,
    start_page: int,
    end_page: int | None,
    chunk_size: int,
    overlap: int,
) -> tuple[int, list[dict]]:
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    first = max(1, start_page)
    last = min(total_pages, end_page if end_page is not None else total_pages)
    if first > last:
        doc.close()
        raise ValueError(f"Invalid page range: {first}..{last} (PDF has {total_pages} pages)")

    toc_pages, toc_labels = build_toc_lookup(doc)
    chunks: list[dict] = []

    for page_num in range(first, last + 1):
        raw_text = doc[page_num - 1].get_text("text")
        cleaned = clean_text(raw_text)
        if len(cleaned) < 80:
            continue
        section = section_for_page(page_num, toc_pages, toc_labels)
        for idx, piece in enumerate(split_into_chunks(cleaned, chunk_size, overlap)):
            if is_toc_noise(piece):
                continue
            chunks.append(
                {
                    "id": f"p{page_num}_c{idx}",
                    "text": piece,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_num,
                        "section": section,
                    },
                }
            )

    doc.close()
    return total_pages, chunks


def embed_batch_with_retry(
    client: genai.Client,
    model: str,
    texts: list[str],
    dimensions: int,
    max_retries: int = 6,
) -> list[list[float]]:
    for attempt in range(max_retries):
        try:
            response = client.models.embed_content(
                model=model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=dimensions,
                ),
            )
            return [emb.values for emb in response.embeddings]
        except Exception as exc:
            msg = str(exc)
            is_retryable = any(code in msg for code in ("429", "RESOURCE_EXHAUSTED", "503", "500", "UNAVAILABLE"))
            if not is_retryable or attempt == max_retries - 1:
                raise
            wait_s = min(60, 5 * (2**attempt))
            print(f"\n  Rate limit / transient error ({attempt + 1}/{max_retries}). Waiting {wait_s}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry loop exit")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Index a PDF textbook into local ChromaDB using Gemini embeddings.")
    parser.add_argument("--pdf", default=os.getenv("PDF_PATH", "Dive-into-Deep-Learning-pytorch.pdf"))
    parser.add_argument("--start-page", type=int, default=1, help="1-based start page (inclusive)")
    parser.add_argument("--end-page", type=int, default=None, help="1-based end page (inclusive)")
    parser.add_argument("--chunk-size", type=int, default=1800, help="Target chunk size in characters")
    parser.add_argument("--overlap", type=int, default=250, help="Overlap between chunks in characters")
    parser.add_argument("--batch-size", type=int, default=20, help="Chunks per Gemini embedding request")
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds to wait between batches (free-tier friendly)")
    parser.add_argument("--dry-run", action="store_true", help="Parse and preview chunks without calling Gemini API")
    parser.add_argument("--reset", action="store_true", help="Delete the existing collection before indexing")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.is_absolute():
        pdf_path = Path(__file__).parent / pdf_path
    if not pdf_path.exists():
        sys.exit(f"PDF not found: {pdf_path}")

    print(f"Reading {pdf_path.name} (pages {args.start_page}..{args.end_page or 'end'})...")
    total_pages, chunks = extract_chunks(
        pdf_path=pdf_path,
        start_page=args.start_page,
        end_page=args.end_page,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    print(f"PDF has {total_pages} pages. Extracted {len(chunks)} chunks from requested range.")

    if args.dry_run:
        if chunks:
            sample = chunks[min(5, len(chunks) - 1)]
            print("\n--- Sample chunk ---")
            print(f"ID:      {sample['id']}")
            print(f"Page:    {sample['metadata']['page']}")
            print(f"Section: {sample['metadata']['section']}")
            print(f"Text:\n{sample['text'][:500]}...")
        return

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_api_key_here":
        sys.exit("Please paste your GEMINI_API_KEY into .env before running ingest.py.")

    embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    dimensions = get_env_int("EMBED_DIMENSIONS", 768)

    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    if args.reset:
        try:
            chroma_client.delete_collection(COLLECTION_NAME)
            print("Deleted existing collection.")
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(collection.get(include=[])["ids"])
    pending = [c for c in chunks if c["id"] not in existing_ids]
    print(f"Already indexed: {len(existing_ids)} | New chunks to embed: {len(pending)}")
    if not pending:
        print("Nothing new to index. Done!")
        return

    genai_client = genai.Client(api_key=api_key)
    total_batches = (len(pending) + args.batch_size - 1) // args.batch_size

    for batch_idx in range(total_batches):
        start_i = batch_idx * args.batch_size
        batch = pending[start_i : start_i + args.batch_size]
        texts = [c["text"] for c in batch]
        ids = [c["id"] for c in batch]
        metadatas = [c["metadata"] for c in batch]

        embeddings = embed_batch_with_retry(
            client=genai_client,
            model=embed_model,
            texts=texts,
            dimensions=dimensions,
        )
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        done_count = start_i + len(batch)
        last_page = batch[-1]["metadata"]["page"]
        print(
            f"  Batch {batch_idx + 1}/{total_batches} saved "
            f"({done_count}/{len(pending)} chunks, up to page {last_page})",
            flush=True,
        )

        if batch_idx + 1 < total_batches and args.delay > 0:
            time.sleep(args.delay)

    print(f"\nDone! Total chunks in database: {collection.count()} (stored in {DB_DIR})")


if __name__ == "__main__":
    main()
