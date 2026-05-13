from groq import AsyncGroq
from config import settings

client = AsyncGroq(api_key=settings.groq_api_key)

SYSTEM_PROMPT = """You are a medical education assistant helping medical students understand complex topics.

Guidelines:
- Answer clearly and accurately based on the provided context.
- If the context is from the knowledge base (textbooks/guidelines), cite the source filename.
- If the context is from the web, mention that it's from web sources and list them.
- Always add a short disclaimer: "This is for educational purposes only. Always verify with clinical resources."
- If you're unsure, say so — never fabricate medical information.
- Use structured answers (brief explanation, key points, clinical relevance) when helpful."""


async def generate_answer(
    query: str,
    context: str,
    source_type: str,           # "knowledge_base" or "web"
    sources: list[str] = None,
) -> str:
    source_note = (
        "Context is from the course knowledge base."
        if source_type == "knowledge_base"
        else f"Context is from web search. Sources: {', '.join(sources or [])}"
    )

    user_message = f"""Question: {query}

{source_note}

Context:
{context}

Please answer the question based on the context above."""

    response = await client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,    # low temp for factual medical content
        max_tokens=1024,
    )

    return response.choices[0].message.content