import asyncio
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from config import settings


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Load model once and cache it — downloads on first run (~90MB)."""
    print(f"Loading embedding model: {settings.embedding_model}")
    return SentenceTransformer(settings.embedding_model)


async def get_embedding(text: str) -> list[float]:
    """
    Generate a 384-dim embedding vector locally using sentence-transformers.
    Runs in a thread pool so it doesn't block the async event loop.
    Free, no API key needed, runs on CPU just fine.
    """
    text = text.replace("\n", " ").strip()
    loop = asyncio.get_event_loop()
    model = _get_model()
    vector = await loop.run_in_executor(
        None, lambda: model.encode(text, normalize_embeddings=True).tolist()
    )
    return vector