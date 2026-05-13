from dataclasses import dataclass
from database import get_supabase
from services.embeddings import get_embedding
from config import settings


@dataclass
class RetrievedChunk:
    content: str
    filename: str
    chunk_index: int
    similarity: float
    metadata: dict


async def search_knowledge_base(query: str) -> list[RetrievedChunk]:
    """
    Embed the query and do a cosine similarity search against stored chunks.
    Returns top-k chunks sorted by similarity.
    """
    query_embedding = await get_embedding(query)
    supabase = get_supabase()

    # Supabase RPC call — matches the SQL function defined below
    result = supabase.rpc(
        "match_documents",
        {
            "query_embedding": query_embedding,
            "match_threshold": 0.0,       # fetch all, we filter ourselves
            "match_count": settings.top_k_chunks,
        },
    ).execute()

    chunks = []
    for row in result.data:
        chunks.append(
            RetrievedChunk(
                content=row["content"],
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                similarity=row["similarity"],
                metadata=row.get("metadata", {}),
            )
        )

    return chunks


def is_kb_relevant(chunks: list[RetrievedChunk]) -> bool:
    """
    Returns True if at least one chunk clears the similarity threshold,
    meaning the KB likely has a good answer.
    """
    if not chunks:
        return False
    return chunks[0].similarity >= settings.similarity_threshold