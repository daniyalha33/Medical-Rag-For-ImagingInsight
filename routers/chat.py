from fastapi import APIRouter
from pydantic import BaseModel
from services.retriever import search_knowledge_base, is_kb_relevant
from services.web_search import web_search
from services.llm import generate_answer

router = APIRouter()


class ChatRequest(BaseModel):
    question: str
    conversation_history: list[dict] = []   # optional, for future multi-turn support


class ChatResponse(BaseModel):
    answer: str
    source: str                 # "knowledge_base" or "web"
    sources: list[str] = []    # filenames or URLs
    similarity_score: float | None = None


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    query = req.question.strip()
    if not query:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # ── Step 1: Search knowledge base ──────────────────────────────────────
    chunks = await search_knowledge_base(query)
    top_score = chunks[0].similarity if chunks else None

    if is_kb_relevant(chunks):
        # Good KB hit — build context from top chunks
        context = "\n\n---\n\n".join(
            f"[{c.filename}, chunk {c.chunk_index}]\n{c.content}"
            for c in chunks
        )
        source_files = list(dict.fromkeys(c.filename for c in chunks))  # deduped

        answer = await generate_answer(
            query=query,
            context=context,
            source_type="knowledge_base",
            sources=source_files,
        )

        return ChatResponse(
            answer=answer,
            source="knowledge_base",
            sources=source_files,
            similarity_score=round(top_score, 4),
        )

    # ── Step 2: Fallback to web search ─────────────────────────────────────
    web_context, web_sources = await web_search(query)

    answer = await generate_answer(
        query=query,
        context=web_context,
        source_type="web",
        sources=web_sources,
    )

    return ChatResponse(
        answer=answer,
        source="web",
        sources=web_sources,
        similarity_score=round(top_score, 4) if top_score is not None else None,
    )