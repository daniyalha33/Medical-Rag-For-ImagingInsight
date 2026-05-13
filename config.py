from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Groq (free) — https://console.groq.com
    groq_api_key: str

    # Supabase
    supabase_url: str
    supabase_service_key: str

    # Tavily (web search fallback) — https://app.tavily.com
    tavily_api_key: str

    # RAG tuning
    similarity_threshold: float = 0.75   # below this → fallback to web
    top_k_chunks: int = 5
    chunk_size: int = 500                # tokens
    chunk_overlap: int = 50

    # LLM (Groq-hosted Llama)
    llm_model: str = "llama-3.1-8b-instant"    # Vision model (Groq-hosted, for medical image analysis)
    vision_model: str = "meta-llama/llama-4-scout-17b-16e-instruct"

    # Embeddings — HuggingFace model run locally (free, no API key needed)
    # 384-dimensional vectors, good multilingual support
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimensions: int = 384

    class Config:
        env_file = ".env"


settings = Settings()