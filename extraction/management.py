import json

from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool

_SYSTEM_PROMPT = """You are a financial analyst extracting management discussion from annual report sections.

Extract management's analysis of:
- Financial performance and key metrics
- Strategic initiatives and business strategy
- Operational highlights
- Challenges and management's response

Return a JSON object with a single key "management_discussion" containing a string summary.

If no management discussion is present, return {"management_discussion": null}."""


async def extract_management_discussion(report_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )

    if not rows:
        return {"management_discussion": None}

    text = "\n\n".join(r["chunk_text"] for r in rows)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.1,
    )

    response = await llm.ainvoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Extract the management discussion from this annual report:\n\n{text[:100000]}"),
        ]
    )

    result = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    return result
