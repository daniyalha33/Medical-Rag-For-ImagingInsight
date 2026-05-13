import pymupdf4llm
import tiktoken
from pathlib import Path
from database import get_supabase
from services.embeddings import get_embedding
from config import settings


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping token-based chunks."""
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunks.append(enc.decode(chunk_tokens))
        start += chunk_size - overlap
    return chunks


async def ingest_pdf(file_path: str, filename: str) -> int:
    """
    Parse a PDF, chunk it, embed each chunk, and store in Supabase.
    Returns the number of chunks stored.
    """
    # 1. Extract markdown-formatted text (preserves tables, headings)
    md_text = pymupdf4llm.to_markdown(file_path)

    # 2. Chunk
    chunks = chunk_text(md_text, settings.chunk_size, settings.chunk_overlap)

    # 3. Embed + store
    supabase = get_supabase()
    stored = 0

    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            continue

        embedding = await get_embedding(chunk)

        supabase.table("documents").insert(
            {
                "filename": filename,
                "chunk_index": i,
                "content": chunk,
                "embedding": embedding,
                "metadata": {"source": "pdf", "total_chunks": len(chunks)},
            }
        ).execute()

        stored += 1

    return stored


async def delete_document(filename: str) -> int:
    """Delete all chunks for a given filename. Returns deleted count."""
    supabase = get_supabase()
    result = (
        supabase.table("documents").delete().eq("filename", filename).execute()
    )
    return len(result.data)