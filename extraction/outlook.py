import json

from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from database import get_pool

_SYSTEM_PROMPT = """You are a financial analyst extracting future outlook from annual report sections.

Extract:
- Forward-looking statements and guidance
- Growth plans and strategic initiatives
- Market expansion or product development plans
- Revenue and earnings guidance if stated
- Key assumptions underlying the outlook

Return a JSON object with a single key "outlook" containing a string summary.

If no outlook information is present, return {"outlook": null}."""


async def extract_outlook(report_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT chunk_text FROM report_embeddings WHERE report_id = $1 ORDER BY chunk_index",
            report_id,
        )

    if not rows:
        return {"outlook": None}

    text = "\n\n".join(r["chunk_text"] for r in rows)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=settings.gemini_api_key,
        temperature=0.1,
    )

    response = await llm.ainvoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Extract the future outlook from this annual report:\n\n{text[:100000]}"),
        ]
    )

    result = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
    return result
