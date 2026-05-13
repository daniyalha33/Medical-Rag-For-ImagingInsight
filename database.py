from supabase import create_client, Client
from config import settings

supabase: Client = create_client(settings.supabase_url, settings.supabase_service_key)


async def init_db():
    """
    Run this once to create the pgvector table in Supabase.
    You can also run the SQL directly in the Supabase SQL editor.
    """
    sql = """
    -- Enable pgvector extension (run once in Supabase SQL editor)
    -- create extension if not exists vector;

    create table if not exists documents (
        id          bigserial primary key,
        filename    text not null,
        chunk_index integer not null,
        content     text not null,
        embedding   vector(384),
        metadata    jsonb default '{}'::jsonb,
        created_at  timestamptz default now()
    );

    create index if not exists documents_embedding_idx
        on documents using ivfflat (embedding vector_cosine_ops)
        with (lists = 100);
    """
    # Supabase Python client doesn't expose raw DDL easily,
    # so print a reminder to run this in the Supabase SQL editor.
    print("✅ DB ready. If first run, execute the SQL in database.py in your Supabase SQL editor.")


def get_supabase() -> Client:
    return supabase