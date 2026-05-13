-- ============================================================
-- Run this in your Supabase SQL Editor (once, before first use)
-- ============================================================

-- 1. Enable pgvector
create extension if not exists vector;

-- 2. Documents table
--    NOTE: 384 dimensions for all-MiniLM-L6-v2 (HuggingFace, free/local)
create table if not exists documents (
    id          bigserial primary key,
    filename    text not null,
    chunk_index integer not null,
    content     text not null,
    embedding   vector(384),
    metadata    jsonb default '{}'::jsonb,
    created_at  timestamptz default now()
);

-- 3. Vector index
create index if not exists documents_embedding_idx
    on documents using ivfflat (embedding vector_cosine_ops)
    with (lists = 100);

-- 4. Match function
create or replace function match_documents(
    query_embedding vector(384),
    match_threshold float,
    match_count     int
)
returns table (
    id          bigint,
    filename    text,
    chunk_index integer,
    content     text,
    metadata    jsonb,
    similarity  float
)
language sql stable
as $$
    select
        id,
        filename,
        chunk_index,
        content,
        metadata,
        1 - (embedding <=> query_embedding) as similarity
    from documents
    where 1 - (embedding <=> query_embedding) > match_threshold
    order by similarity desc
    limit match_count;
$$;