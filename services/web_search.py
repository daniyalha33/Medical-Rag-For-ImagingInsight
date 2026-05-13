from tavily import TavilyClient
from config import settings

_client = TavilyClient(api_key=settings.tavily_api_key)


async def web_search(query: str) -> tuple[str, list[str]]:
    """
    Search the web using Tavily.
    Returns (formatted_context, list_of_source_urls).
    """
    # add medical context to the query for better results
    medical_query = f"{query} medical"

    response = _client.search(
        query=medical_query,
        search_depth="advanced",
        max_results=5,
        include_answer=True,          # Tavily synthesizes a direct answer
    )

    sources = [r["url"] for r in response.get("results", [])]

    # Build context from Tavily's synthesized answer + individual results
    context_parts = []
    if response.get("answer"):
        context_parts.append(f"Summary: {response['answer']}")

    for r in response.get("results", [])[:4]:
        snippet = r.get("content", "").strip()
        if snippet:
            context_parts.append(f"Source ({r['url']}):\n{snippet}")

    context = "\n\n---\n\n".join(context_parts)
    return context, sources